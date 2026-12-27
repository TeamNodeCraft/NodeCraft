//! PartDown 2 3D B-Rep feature evaluators (`extrude`, `cut`, `hole`, `fillet`,
//! `chamfer`, `revolve`, `loft`, `tube`, `shell`, `mirror`, `repeat`, `spin`).

use nodecraft_partdown::{CallArg, Expr};
use nodecraft_solidcore::SolidBody;
use scx_brep::{Brep as ScxBrep, EdgeShape};

use super::PdEnv;
use super::helpers::{point_touches_sel, thread_tap_drill_mm};
use super::types::{EdgeQuery, FaceSelection, FeatureRecord, PdFrame, PdSketch, PdValue};
use crate::scx_host::BodyHandle;

impl<'a, 'k> PdEnv<'a, 'k> {
    pub(super) fn eval_feature(&mut self, name: &str, expr: &Expr) -> Result<(), String> {
        let Expr::Call { callee, args } = expr else {
            return Err("feature statement must be a function call".into());
        };
        let Expr::Ident(fn_name) = callee.as_ref() else {
            return Err("feature callee must be an identifier".into());
        };

        match fn_name.as_str() {
            "extrude" => self.eval_extrude(name, args),
            "cut" => self.eval_cut(name, args),
            "hole" => self.eval_hole(name, args),
            "fillet" => self.eval_blend(name, args, false),
            "chamfer" => self.eval_blend(name, args, true),
            "revolve" => self.eval_revolve(name, args),
            "loft" => self.eval_loft(name, args),
            "tube" => self.eval_tube(name, args),
            "path" => self.eval_path_feature(name, args, false),
            "curve" => self.eval_path_feature(name, args, true),
            "shell" => self.eval_shell(name, args),
            "sew" => self.eval_sew(name, args),
            "skin" => self.eval_skin(name, args),
            "mirror" => self.eval_mirror_feature(name, args),
            "repeat" => self.eval_repeat_feature(name, args),
            "spin" => self.eval_spin_feature(name, args),
            other => Err(format!("feature `{other}(...)` is not yet implemented")),
        }
    }

    fn eval_path_feature(
        &mut self,
        _name: &str,
        args: &[CallArg],
        default_smooth: bool,
    ) -> Result<(), String> {
        let along = if let Some(v) = self.eval_named_opt(args, "along")? {
            v
        } else {
            self.eval_pos_arg(args, 0)?
        };
        let raw_pts = match along {
            PdValue::List(items) => {
                items.iter().map(PdValue::as_point3).collect::<Result<Vec<_>, _>>()?
            }
            _ => return Err("path/curve expects a list of 3D points (`along: [...]`)".into()),
        };
        let smooth =
            self.eval_named_opt(args, "smooth")?.map(|v| v.as_bool()).unwrap_or(default_smooth);
        let closed = self.eval_named_opt(args, "closed")?.is_some_and(|v| v.as_bool());
        let samples = self
            .eval_named_opt(args, "samples")?
            .and_then(|v| v.as_f64().ok())
            .map(|n| n.round().clamp(2.0, 64.0) as usize)
            .unwrap_or(12);

        let (points, fit) = if smooth {
            let sampled = crate::sample_catmull_rom_3d(&raw_pts, samples, closed);
            (sampled, Some(raw_pts))
        } else {
            let mut pts = raw_pts;
            if closed && pts.len() >= 2 && pts.first() != pts.last() {
                pts.push(pts[0]);
            }
            (pts, None)
        };
        self.host.emit_path(points, fit)
    }

    fn value_to_point_grid(val: &PdValue) -> Result<Vec<Vec<[f64; 3]>>, String> {
        let PdValue::List(rows) = val else {
            return Err(format!("expected list of 3D point curves for surface grid, got {val:?}"));
        };
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let PdValue::List(pts) = row else {
                return Err(format!("expected list of 3D points in surface row, got {row:?}"));
            };
            let mut row_pts = Vec::with_capacity(pts.len());
            for p in pts {
                row_pts.push(p.as_point3()?);
            }
            out.push(row_pts);
        }
        Ok(out)
    }

    fn value_to_surface_grids(val: &PdValue) -> Result<Vec<Vec<Vec<[f64; 3]>>>, String> {
        let PdValue::List(items) = val else {
            return Err(format!("sew expects a list of surface grids, got {val:?}"));
        };
        items.iter().map(Self::value_to_point_grid).collect()
    }

    fn eval_sew(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let grids_val = self.eval_pos_arg(args, 0)?;
        let grids = Self::value_to_surface_grids(&grids_val)?;
        let body = self.host.sew_point_grids(&grids)?;
        let bounds = self.host.bounds(body)?;
        self.merge_solid(body)?;
        self.features.insert(
            name.to_owned(),
            FeatureRecord { bounds, tool_body: Some(body), is_cut: false },
        );
        Ok(())
    }

    fn eval_skin(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let grid_val = self.eval_pos_arg(args, 0)?;
        let grid = Self::value_to_point_grid(&grid_val)?;
        let thick =
            self.eval_named_opt(args, "thick")?.and_then(|v| v.as_f64().ok()).unwrap_or(0.0);
        let body = self.host.skin_point_grid(&grid, thick)?;
        let bounds = self.host.bounds(body)?;
        self.merge_solid(body)?;
        self.features.insert(
            name.to_owned(),
            FeatureRecord { bounds, tool_body: Some(body), is_cut: false },
        );
        Ok(())
    }

    fn eval_extrude(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let sketch = match self.eval_pos_arg(args, 0)? {
            PdValue::Sketch(s) => s,
            other => return Err(format!("extrude expects a sketch, got {other:?}")),
        };
        let height = self.eval_pos_arg(args, 1)?.as_f64()?;
        let down = self.eval_named_opt(args, "down")?.is_some_and(|v| v.as_bool());
        let both = self.eval_named_opt(args, "both")?.is_some_and(|v| v.as_bool());
        let from = self.eval_named_opt(args, "from")?.and_then(|v| v.as_f64().ok()).unwrap_or(0.0);

        let body = self.extrude_sketch_on_frame(&sketch, height, from, down, both)?;
        let bounds = self.host.bounds(body)?;
        self.merge_solid(body)?;
        self.features.insert(
            name.to_owned(),
            FeatureRecord { bounds, tool_body: Some(body), is_cut: false },
        );
        Ok(())
    }

    fn eval_cut(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let Some(base) = self.current_body else {
            return Err("cut requires an existing solid".into());
        };
        if let Some(above) = self.eval_named_opt(args, "above")? {
            let frame = match above {
                PdValue::Frame(f) => f,
                PdValue::Face(sel) => self.face_to_frame(&sel)?,
                _ => return Err("cut(above:) expects a plane".into()),
            };
            let cutter = self.make_halfspace_box(&frame, false)?;
            let next = self.host.subtract(base, cutter)?;
            self.current_body = Some(next);
            let bounds = self.host.bounds(cutter).unwrap_or([0.0; 6]);
            self.features.insert(
                name.to_owned(),
                FeatureRecord { bounds, tool_body: Some(cutter), is_cut: true },
            );
            return Ok(());
        }
        if let Some(below) = self.eval_named_opt(args, "below")? {
            let frame = match below {
                PdValue::Frame(f) => f,
                PdValue::Face(sel) => self.face_to_frame(&sel)?,
                _ => return Err("cut(below:) expects a plane".into()),
            };
            let cutter = self.make_halfspace_box(&frame, true)?;
            let next = self.host.subtract(base, cutter)?;
            self.current_body = Some(next);
            let bounds = self.host.bounds(cutter).unwrap_or([0.0; 6]);
            self.features.insert(
                name.to_owned(),
                FeatureRecord { bounds, tool_body: Some(cutter), is_cut: true },
            );
            return Ok(());
        }

        if let Some(sew_val) = self.eval_named_opt(args, "sew")? {
            let grids = Self::value_to_surface_grids(&sew_val)?;
            let outside = self.eval_named_opt(args, "outside")?.is_some_and(|v| v.as_bool());
            let cutter = self.host.sew_point_grids(&grids)?;
            let bounds = self.host.bounds(cutter)?;
            let next = if outside {
                self.host.intersect(base, cutter)?
            } else {
                self.host.subtract(base, cutter)?
            };
            self.current_body = Some(next);
            self.features.insert(
                name.to_owned(),
                FeatureRecord { bounds, tool_body: Some(cutter), is_cut: true },
            );
            return Ok(());
        }

        let sketch = match self.eval_pos_arg(args, 0)? {
            PdValue::Sketch(s) => s,
            other => return Err(format!("cut expects a sketch, got {other:?}")),
        };
        let depth_opt = self.eval_named_opt(args, "depth")?.and_then(|v| v.as_f64().ok());
        let both = self.eval_named_opt(args, "both")?.is_some_and(|v| v.as_bool());
        let outside = self.eval_named_opt(args, "outside")?.is_some_and(|v| v.as_bool());
        let from = self.eval_named_opt(args, "from")?.and_then(|v| v.as_f64().ok()).unwrap_or(0.0);

        let b = self.host.bounds(base)?;
        let span =
            ((b[3] - b[0]).abs() + (b[4] - b[1]).abs() + (b[5] - b[2]).abs()).max(100.0) * 2.0;
        let cutter = if let Some(d) = depth_opt {
            // Cut goes inward (opposite to extrude normal)
            self.extrude_sketch_on_frame(&sketch, d + 0.5, from - 0.5, true, both)?
        } else {
            self.extrude_sketch_on_frame(&sketch, span, 0.0, true, true)?
        };
        let bounds = self.host.bounds(cutter)?;
        let next = if outside {
            self.host.intersect(base, cutter)?
        } else {
            self.host.subtract(base, cutter)?
        };
        self.current_body = Some(next);
        self.features.insert(
            name.to_owned(),
            FeatureRecord { bounds, tool_body: Some(cutter), is_cut: true },
        );
        Ok(())
    }

    fn eval_hole(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let Some(base) = self.current_body else {
            return Err("hole requires an existing solid".into());
        };
        let frame =
            self.resolve_frame_expr(&args.first().ok_or("hole missing face/frame")?.value)?;
        let at_val = self.eval_named_opt(args, "at")?.ok_or("hole missing `at:`")?;
        let pts = at_val.as_points2()?;
        let diam = if let Some(d) = self.eval_named_opt(args, "d")? {
            d.as_f64()?
        } else if let Some(r) = self.eval_named_opt(args, "r")? {
            r.as_f64()? * 2.0
        } else if let Some(PdValue::String(thread)) = self.eval_named_opt(args, "thread")? {
            thread_tap_drill_mm(&thread)
        } else {
            return Err("hole requires `d:`, `r:`, or `thread:`".into());
        };
        let b = self.host.bounds(base)?;
        let through_depth =
            ((b[3] - b[0]).abs() + (b[4] - b[1]).abs() + (b[5] - b[2]).abs()).max(50.0) * 2.0;
        let depth = self
            .eval_named_opt(args, "depth")?
            .and_then(|v| v.as_f64().ok())
            .unwrap_or(through_depth);
        let cb_d = self.eval_named_opt(args, "counterbore_d")?.and_then(|v| v.as_f64().ok());
        let cb_depth =
            self.eval_named_opt(args, "counterbore_depth")?.and_then(|v| v.as_f64().ok());
        let cs_d = self.eval_named_opt(args, "countersink_d")?.and_then(|v| v.as_f64().ok());

        let mut cutters = Vec::new();
        for pt in &pts {
            // Drill along -frame.z starting slightly above (+0.5) so boolean cuts cleanly
            let start = frame.to_world([pt[0], pt[1], 0.5]);
            let drill_len = depth + 0.5;
            let mut cyl = self.host.make_cylinder(diam * 0.5, drill_len)?;
            // Orient +Z of cylinder along -frame.z
            let drill_frame = PdFrame::from_origin_z(
                start,
                [-frame.z[0], -frame.z[1], -frame.z[2]],
                Some(frame.x),
            );
            cyl = self.transform_body_by_frame(cyl, &drill_frame)?;
            cutters.push(cyl);

            if let (Some(cbd), Some(cbh)) = (cb_d, cb_depth) {
                let mut cb = self.host.make_cylinder(cbd * 0.5, cbh + 0.5)?;
                cb = self.transform_body_by_frame(cb, &drill_frame)?;
                cutters.push(cb);
            }
            if let Some(csd) = cs_d {
                let cs_h = ((csd - diam) * 0.5).max(0.5);
                let mut cs = self.host.make_cone(csd * 0.5, diam * 0.5, cs_h + 0.5)?;
                cs = self.transform_body_by_frame(cs, &drill_frame)?;
                cutters.push(cs);
            }
        }

        let next = self.host.subtract_all(base, &cutters)?;
        self.current_body = Some(next);
        let bounds = cutters.first().and_then(|c| self.host.bounds(*c).ok()).unwrap_or(b);
        self.features.insert(
            name.to_owned(),
            FeatureRecord { bounds, tool_body: cutters.first().copied(), is_cut: true },
        );
        Ok(())
    }

    fn eval_blend(&mut self, name: &str, args: &[CallArg], is_chamfer: bool) -> Result<(), String> {
        let Some(base) = self.current_body else {
            return Err("fillet/chamfer requires an existing solid".into());
        };
        let query = match self.eval_pos_arg(args, 0)? {
            PdValue::Edges(q) => q,
            _ => EdgeQuery { faces_a: None, faces_b: None, filter: None, near: None },
        };
        let size = self.eval_pos_arg(args, 1)?.as_f64()?;
        let edge_indices = self.select_edges_for_query(base, &query)?;
        if edge_indices.is_empty() {
            return Err("no matching edges found for fillet/chamfer".into());
        }
        let next = if is_chamfer {
            self.host.chamfer_edges(base, &edge_indices, size)?
        } else {
            self.host.fillet_edges(base, &edge_indices, size)?
        };
        let bounds = self.host.bounds(next)?;
        self.current_body = Some(next);
        self.features
            .insert(name.to_owned(), FeatureRecord { bounds, tool_body: None, is_cut: false });
        Ok(())
    }

    fn eval_revolve(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let sketch = match self.eval_pos_arg(args, 0)? {
            PdValue::Sketch(s) => s,
            other => return Err(format!("revolve expects a sketch, got {other:?}")),
        };
        let pts = sketch.shape.add_loops.first().ok_or("revolve sketch is empty")?.to_polygon();
        let angle =
            self.eval_named_opt(args, "angle")?.map(|v| v.as_f64()).transpose()?.unwrap_or(360.0);
        let mut body = self.host.revolve_profile(&pts, angle)?;
        // `revolve_profile` revolves (r, z) around Z in world space.
        // If sketch is on xz (x=r, y=z), that's already aligned with world Z!
        if (sketch.plane.z[1].abs() - 1.0).abs() > 0.1 {
            body = self.transform_body_by_frame(body, &sketch.plane)?;
        }
        let bounds = self.host.bounds(body)?;
        self.merge_solid(body)?;
        self.features.insert(
            name.to_owned(),
            FeatureRecord { bounds, tool_body: Some(body), is_cut: false },
        );
        Ok(())
    }

    fn eval_loft(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let list = match self.eval_pos_arg(args, 0)? {
            PdValue::List(items) => items,
            other => return Err(format!("loft expects a list of sketches, got {other:?}")),
        };
        let mut stations = Vec::with_capacity(list.len());
        for item in list {
            let PdValue::Sketch(sk) = item else {
                return Err("loft elements must be sketches".into());
            };
            let pts = sk.shape.add_loops.first().ok_or("loft sketch is empty")?.to_polygon();
            let (mut cx, mut cy) = (0.0, 0.0);
            for p in &pts {
                cx += p[0];
                cy += p[1];
            }
            cx /= pts.len() as f64;
            cy /= pts.len() as f64;
            let r =
                pts.iter().map(|p| (p[0] - cx).hypot(p[1] - cy)).sum::<f64>() / pts.len() as f64;
            let w = sk.plane.to_world([cx, cy, 0.0]);
            stations.push([w[0], w[1], w[2], r.max(0.1)]);
        }
        let body = self.host.loft_circles(&stations)?;
        let bounds = self.host.bounds(body)?;
        self.merge_solid(body)?;
        self.features.insert(
            name.to_owned(),
            FeatureRecord { bounds, tool_body: Some(body), is_cut: false },
        );
        Ok(())
    }

    fn eval_tube(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let along = self.eval_named_opt(args, "along")?.ok_or("tube requires `along:`")?;
        let pts = match along {
            PdValue::List(items) => {
                items.iter().map(PdValue::as_point3).collect::<Result<Vec<_>, _>>()?
            }
            _ => return Err("tube `along:` must be a list of 3D points".into()),
        };
        let r = if let Some(d) = self.eval_named_opt(args, "d")? {
            d.as_f64()? * 0.5
        } else if let Some(r) = self.eval_named_opt(args, "r")? {
            r.as_f64()?
        } else {
            return Err("tube requires `d:` or `r:`".into());
        };
        let body = self.host.pipe(&pts, r)?;
        let bounds = self.host.bounds(body)?;
        self.merge_solid(body)?;
        self.features.insert(
            name.to_owned(),
            FeatureRecord { bounds, tool_body: Some(body), is_cut: false },
        );
        Ok(())
    }

    fn eval_shell(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let Some(base) = self.current_body else {
            return Err("shell requires an existing solid".into());
        };
        let wall = self.eval_named_opt(args, "wall")?.ok_or("shell requires `wall:`")?.as_f64()?;
        let open_sel = self.eval_named_opt(args, "open")?;
        let open_faces = match open_sel {
            Some(PdValue::Face(sel)) => self.select_faces_for_sel(base, &sel)?,
            _ => Vec::new(),
        };
        let next = self.host.shell(base, wall, &open_faces)?;
        let bounds = self.host.bounds(next)?;
        self.current_body = Some(next);
        self.features
            .insert(name.to_owned(), FeatureRecord { bounds, tool_body: None, is_cut: false });
        Ok(())
    }

    fn eval_mirror_feature(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let Some(base) = self.current_body else {
            return Err("mirror requires an existing solid".into());
        };
        let across = self.eval_named_opt(args, "across")?;
        let normal = match across {
            Some(PdValue::Frame(f)) => f.z,
            _ => [1.0, 0.0, 0.0],
        };
        let feat_val = self.eval_pos_arg(args, 0)?;
        let (tool, is_cut) = match feat_val {
            PdValue::Feature(ref fname) => self
                .features
                .get(fname)
                .map(|r| (r.tool_body.unwrap_or(base), r.is_cut))
                .unwrap_or((base, false)),
            _ => (base, false),
        };
        let mirrored = self.host.mirror(tool, normal[0], normal[1], normal[2])?;
        let next = if is_cut {
            self.host.subtract(base, mirrored)?
        } else {
            self.host.union(base, mirrored)?
        };
        let bounds = self.host.bounds(mirrored)?;
        self.current_body = Some(next);
        self.features
            .insert(name.to_owned(), FeatureRecord { bounds, tool_body: Some(mirrored), is_cut });
        Ok(())
    }

    fn eval_repeat_feature(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let Some(base) = self.current_body else {
            return Err("repeat requires an existing solid".into());
        };
        let feat_val = self.eval_pos_arg(args, 0)?;
        let (tool, is_cut) = match feat_val {
            PdValue::Feature(ref fname) => self
                .features
                .get(fname)
                .and_then(|r| r.tool_body.map(|t| (t, r.is_cut)))
                .ok_or_else(|| format!("feature '{fname}' cannot be repeated"))?,
            _ => return Err("repeat expects a feature name".into()),
        };
        let count =
            self.eval_named_opt(args, "count")?.ok_or("repeat requires `count:`")?.as_f64()?
                as usize;
        let by = self.eval_named_opt(args, "by")?.ok_or("repeat requires `by:`")?.as_point3()?;
        let mut cur = base;
        for i in 1..count {
            let f = i as f64;
            let copy = self.host.translate(tool, by[0] * f, by[1] * f, by[2] * f)?;
            cur =
                if is_cut { self.host.subtract(cur, copy)? } else { self.host.union(cur, copy)? };
        }
        self.current_body = Some(cur);
        let bounds = self.host.bounds(cur)?;
        self.features
            .insert(name.to_owned(), FeatureRecord { bounds, tool_body: Some(tool), is_cut });
        Ok(())
    }

    fn eval_spin_feature(&mut self, name: &str, args: &[CallArg]) -> Result<(), String> {
        let Some(base) = self.current_body else {
            return Err("spin requires an existing solid".into());
        };
        let feat_val = self.eval_pos_arg(args, 0)?;
        let (tool, is_cut) = match feat_val {
            PdValue::Feature(ref fname) => self
                .features
                .get(fname)
                .and_then(|r| r.tool_body.map(|t| (t, r.is_cut)))
                .ok_or_else(|| format!("feature '{fname}' cannot be spun"))?,
            _ => return Err("spin expects a feature name".into()),
        };
        let count =
            self.eval_named_opt(args, "count")?.ok_or("spin requires `count:`")?.as_f64()? as usize;
        let step = self
            .eval_named_opt(args, "step")?
            .and_then(|v| v.as_f64().ok())
            .unwrap_or(360.0 / count.max(1) as f64);
        let mut cur = base;
        for i in 1..count {
            let copy = self.host.rotate_deg(tool, 0.0, 0.0, step * i as f64)?;
            cur =
                if is_cut { self.host.subtract(cur, copy)? } else { self.host.union(cur, copy)? };
        }
        self.current_body = Some(cur);
        let bounds = self.host.bounds(cur)?;
        self.features
            .insert(name.to_owned(), FeatureRecord { bounds, tool_body: Some(tool), is_cut });
        Ok(())
    }

    fn extrude_sketch_on_frame(
        &mut self,
        sketch: &PdSketch,
        height: f64,
        from: f64,
        down: bool,
        both: bool,
    ) -> Result<BodyHandle, String> {
        let mut add_bodies = Vec::new();
        for loop_2d in &sketch.shape.add_loops {
            let mut b =
                self.host.extrude_segments(loop_2d.to_segments()?, height.abs().max(1e-3))?;
            let z_shift = if both {
                -height * 0.5
            } else if down {
                -from - height
            } else {
                from
            };
            if z_shift.abs() > 1e-9 {
                b = self.host.translate(b, 0.0, 0.0, z_shift)?;
            }
            b = self.transform_body_by_frame(b, &sketch.plane)?;
            add_bodies.push(b);
        }
        let mut result =
            if add_bodies.len() == 1 { add_bodies[0] } else { self.host.union_all(&add_bodies)? };

        if !sketch.shape.sub_loops.is_empty() {
            let mut cutters = Vec::new();
            for loop_2d in &sketch.shape.sub_loops {
                let mut c =
                    self.host.extrude_segments(loop_2d.to_segments()?, height.abs() + 2.0)?;
                let z_shift = if both {
                    -height * 0.5 - 1.0
                } else if down {
                    -from - height - 1.0
                } else {
                    from - 1.0
                };
                c = self.host.translate(c, 0.0, 0.0, z_shift)?;
                c = self.transform_body_by_frame(c, &sketch.plane)?;
                cutters.push(c);
            }
            result = self.host.subtract_all(result, &cutters)?;
        }
        Ok(result)
    }

    fn make_halfspace_box(&mut self, frame: &PdFrame, below: bool) -> Result<BodyHandle, String> {
        let size = 1000.0;
        let mut b = self.host.make_box(size, size, size)?;
        let z_off = if below { -size * 0.5 } else { size * 0.5 };
        b = self.host.translate(b, 0.0, 0.0, z_off)?;
        self.transform_body_by_frame(b, frame)
    }

    fn transform_body_by_frame(
        &mut self,
        handle: BodyHandle,
        frame: &PdFrame,
    ) -> Result<BodyHandle, String> {
        let affine = frame.to_affine();
        // Fast identity skip
        if frame.origin == [0.0, 0.0, 0.0]
            && frame.x == [1.0, 0.0, 0.0]
            && frame.y == [0.0, 1.0, 0.0]
            && frame.z == [0.0, 0.0, 1.0]
        {
            return Ok(handle);
        }
        let source = self.host.take_outputs(&[handle])?.into_iter().next().ok_or("missing body")?;
        let doc = nodecraft_kernel_profile::document();
        let mut draft = source.brep().inner().edit();
        draft.transform(&affine, &doc).map_err(|e| e.to_string())?;
        let (transformed, _) = draft.finish(&doc).map_err(|e| e.to_string())?;
        // Push transformed solid back via host
        let new_solid = SolidBody::new(source.brep().with_inner(transformed));
        Ok(self.host.push_external_body(new_solid))
    }

    pub(super) fn merge_solid(&mut self, next: BodyHandle) -> Result<(), String> {
        if let Some(cur) = self.current_body {
            match self.host.union(cur, next) {
                Ok(merged) => self.current_body = Some(merged),
                Err(_) => self.extra_bodies.push(next),
            }
        } else {
            self.current_body = Some(next);
        }
        Ok(())
    }

    fn select_faces_for_sel(
        &self,
        handle: BodyHandle,
        sel: &FaceSelection,
    ) -> Result<Vec<usize>, String> {
        let body = self.host.take_outputs(&[handle])?.into_iter().next().ok_or("missing body")?;
        let target = match sel.dir.as_str() {
            "top" | "end" => [0.0, 0.0, 1.0],
            "bottom" | "start" => [0.0, 0.0, -1.0],
            "front" => [0.0, -1.0, 0.0],
            "back" => [0.0, 1.0, 0.0],
            "left" => [-1.0, 0.0, 0.0],
            "right" => [1.0, 0.0, 0.0],
            _ => {
                return Ok((0..body.brep().faces().len()).collect());
            }
        };
        Ok(crate::topo::query_faces_by_normal(body.brep(), target, 15.0))
    }

    fn select_edges_for_query(
        &self,
        handle: BodyHandle,
        query: &EdgeQuery,
    ) -> Result<Vec<usize>, String> {
        let body = self.host.take_outputs(&[handle])?.into_iter().next().ok_or("missing body")?;
        let brep: &ScxBrep = body.brep().inner();

        let allowed_set: Option<std::collections::HashSet<usize>> =
            query.filter.as_deref().and_then(|f| match f {
                "concave" | "convex" | "vertical" | "horizontal" | "circular" => {
                    Some(crate::topo::query_edges_by_mode(body.brep(), f).into_iter().collect())
                }
                _ => None,
            });

        let mut matched = Vec::new();
        let near_pt = query.near;
        let mut best_near: Option<(f64, usize)> = None;

        for (idx, edge) in brep.edges().enumerate() {
            if let Some(ref allowed) = allowed_set
                && !allowed.contains(&idx)
            {
                continue;
            }
            let EdgeShape::Curve { curve, interval } = edge.shape() else {
                continue;
            };
            let mid = curve.point(0.5 * (interval.min() + interval.max()));

            if let Some(np) = near_pt {
                let d = (mid.x - np[0]).hypot(mid.y - np[1]).hypot(mid.z - np[2]);
                if best_near.is_none_or(|(best_d, _)| d < best_d) {
                    best_near = Some((d, idx));
                }
            }

            let near_a = query.faces_a.as_ref().is_none_or(|fa| point_touches_sel(mid, fa));
            let near_b = query.faces_b.as_ref().is_none_or(|fb| point_touches_sel(mid, fb));
            if !(near_a && near_b) {
                continue;
            }
            matched.push(idx);
        }

        if near_pt.is_some()
            && let Some((_, idx)) = best_near
        {
            return Ok(vec![idx]);
        }
        Ok(matched)
    }

    // -----------------------------------------------------------------------
    // Expression evaluator
    // -----------------------------------------------------------------------
}
