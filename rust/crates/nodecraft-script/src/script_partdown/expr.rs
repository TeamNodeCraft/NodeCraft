//! PartDown 2 expression and built-in function call evaluator.

use std::f64::consts::PI;

use nodecraft_partdown::{BinaryOp, CallArg, Expr, UnaryOp, convert_unit};

use super::PdEnv;
use super::helpers::{make_circle_2d, make_gear_2d, make_slot_2d};
use super::types::{EdgeQuery, FaceSelection, PdFrame, PdValue, Shape2D};

impl<'a, 'k> PdEnv<'a, 'k> {
    pub(super) fn eval_pos_arg(&mut self, args: &[CallArg], pos: usize) -> Result<PdValue, String> {
        let mut idx = 0;
        for arg in args {
            if arg.name.is_none() {
                if idx == pos {
                    return self.eval_expr(&arg.value);
                }
                idx += 1;
            }
        }
        Err(format!("missing positional argument {pos}"))
    }

    pub(super) fn eval_named_opt(
        &mut self,
        args: &[CallArg],
        key: &str,
    ) -> Result<Option<PdValue>, String> {
        for arg in args {
            if arg.name.as_deref() == Some(key) {
                return Ok(Some(self.eval_expr(&arg.value)?));
            }
        }
        Ok(None)
    }

    pub(super) fn eval_expr(&mut self, expr: &Expr) -> Result<PdValue, String> {
        match expr {
            Expr::Number { value, unit } => {
                let v = if let Some(u) = unit {
                    convert_unit(*value, u).unwrap_or(*value)
                } else {
                    *value
                };
                Ok(PdValue::Number(v))
            }
            Expr::Bool(b) => Ok(PdValue::Bool(*b)),
            Expr::String(s) => Ok(PdValue::String(s.clone())),
            Expr::Ident(name) => {
                if let Some(v) = self.vars.get(name) {
                    Ok(v.clone())
                } else if let Some(rec) = self.features.get(name) {
                    Ok(PdValue::Face(FaceSelection {
                        feature_bounds: Some(rec.bounds),
                        dir: "all".into(),
                        near: None,
                    }))
                } else {
                    // Bare keyword identifiers like `concave`, `vertical`, `x`, `y`, `z`, `both`
                    Ok(PdValue::String(name.clone()))
                }
            }
            Expr::List(items) => {
                let vals =
                    items.iter().map(|e| self.eval_expr(e)).collect::<Result<Vec<_>, _>>()?;
                Ok(PdValue::List(vals))
            }
            Expr::Map(_) => Ok(PdValue::None),
            Expr::Range { start, .. } => self.eval_expr(start),
            Expr::Unary { op, expr } => {
                let v = self.eval_expr(expr)?;
                match op {
                    UnaryOp::Neg => Ok(PdValue::Number(-v.as_f64()?)),
                    UnaryOp::Guess => Ok(v),
                }
            }
            Expr::Binary { op, left, right } => {
                // PartDown fractional unit literals like `3/4 inch` -> (3 / 4) * 25.4 mm.
                if *op == BinaryOp::Div
                    && let (
                        Expr::Number { value: num, unit: None },
                        Expr::Number { value: den, unit: Some(u) },
                    ) = (left.as_ref(), right.as_ref())
                    && den.abs() > 1e-12
                    && let Some(conv) = convert_unit(*num / *den, u)
                {
                    return Ok(PdValue::Number(conv));
                }
                let l = self.eval_expr(left)?;
                let r = self.eval_expr(right)?;
                match (&l, &r, op) {
                    (PdValue::Shape2D(a), PdValue::Shape2D(b), BinaryOp::Add) => {
                        Ok(PdValue::Shape2D(a.union_with(b)))
                    }
                    (PdValue::Shape2D(a), PdValue::Shape2D(b), BinaryOp::Sub) => {
                        Ok(PdValue::Shape2D(a.subtract(b)))
                    }
                    (PdValue::Number(a), PdValue::Number(b), _) => Ok(match op {
                        BinaryOp::Add => PdValue::Number(a + b),
                        BinaryOp::Sub => PdValue::Number(a - b),
                        BinaryOp::Mul => PdValue::Number(a * b),
                        BinaryOp::Div => PdValue::Number(if b.abs() > 1e-12 { a / b } else { 0.0 }),
                        BinaryOp::Eq => PdValue::Bool((a - b).abs() < 1e-9),
                        BinaryOp::Ne => PdValue::Bool((a - b).abs() >= 1e-9),
                        BinaryOp::Lt => PdValue::Bool(a < b),
                        BinaryOp::Le => PdValue::Bool(a <= b),
                        BinaryOp::Gt => PdValue::Bool(a > b),
                        BinaryOp::Ge => PdValue::Bool(a >= b),
                        BinaryOp::And => PdValue::Number(*a),
                    }),
                    _ => Err(format!("cannot apply {op:?} to {l:?} and {r:?}")),
                }
            }
            Expr::Member { object, field } => {
                let obj = self.eval_expr(object)?;
                match obj {
                    PdValue::Feature(fname) => {
                        let bounds = self.features.get(&fname).map(|r| r.bounds);
                        Ok(PdValue::Face(FaceSelection {
                            feature_bounds: bounds,
                            dir: field.clone(),
                            near: None,
                        }))
                    }
                    PdValue::Face(mut sel) => {
                        sel.dir = field.clone();
                        Ok(PdValue::Face(sel))
                    }
                    _ => Ok(PdValue::String(field.clone())),
                }
            }
            Expr::Index { object, index } => {
                let obj = self.eval_expr(object)?;
                let idx = self.eval_expr(index)?.as_f64()? as usize;
                match obj {
                    PdValue::List(items) => {
                        items.get(idx).cloned().ok_or_else(|| format!("index {idx} out of bounds"))
                    }
                    other => Ok(other),
                }
            }
            Expr::Call { callee, args } => self.eval_call(callee, args),
        }
    }

    fn eval_call(&mut self, callee: &Expr, args: &[CallArg]) -> Result<PdValue, String> {
        let Expr::Ident(name) = callee else {
            // Method call like `block.top.near([x, y, z])`
            if let Expr::Member { object, field } = callee
                && field == "near"
            {
                let mut obj = self.eval_expr(object)?;
                let pt = self.eval_pos_arg(args, 0)?.as_point3()?;
                if let PdValue::Face(ref mut sel) = obj {
                    sel.near = Some(pt);
                }
                return Ok(obj);
            }
            return Err("unsupported call target".into());
        };

        // User-defined `formula(...)`
        if let Some(PdValue::Formula { params, body }) = self.vars.get(name).cloned() {
            let saved = self.vars.clone();
            for (i, pname) in params.iter().enumerate() {
                if let Ok(val) = self.eval_pos_arg(args, i) {
                    self.vars.insert(pname.clone(), val);
                }
            }
            let out = self.eval_expr(&body);
            self.vars = saved;
            return out;
        }

        match name.as_str() {
            // Planes with offset: xy(10), xz(10), yz(10)
            "xy" => Ok(PdValue::Frame(PdFrame::xy(self.eval_pos_arg(args, 0)?.as_f64()?))),
            "xz" => Ok(PdValue::Frame(PdFrame::xz(self.eval_pos_arg(args, 0)?.as_f64()?))),
            "yz" => Ok(PdValue::Frame(PdFrame::yz(self.eval_pos_arg(args, 0)?.as_f64()?))),
            "place" => {
                let origin = self
                    .eval_named_opt(args, "origin")?
                    .map(|v| v.as_point3())
                    .transpose()?
                    .unwrap_or([0.0, 0.0, 0.0]);
                let z = self
                    .eval_named_opt(args, "z")?
                    .map(|v| v.as_point3())
                    .transpose()?
                    .unwrap_or([0.0, 0.0, 1.0]);
                let x = self.eval_named_opt(args, "x")?.map(|v| v.as_point3()).transpose()?;
                Ok(PdValue::Frame(PdFrame::from_origin_z(origin, z, x)))
            }
            // Math functions (angles in degrees per PartDown spec!)
            "min" => Ok(PdValue::Number(
                self.eval_pos_arg(args, 0)?.as_f64()?.min(self.eval_pos_arg(args, 1)?.as_f64()?),
            )),
            "max" => Ok(PdValue::Number(
                self.eval_pos_arg(args, 0)?.as_f64()?.max(self.eval_pos_arg(args, 1)?.as_f64()?),
            )),
            "abs" => Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.abs())),
            "sqrt" => Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.max(0.0).sqrt())),
            "sin" => Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.to_radians().sin())),
            "cos" => Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.to_radians().cos())),
            "tan" => Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.to_radians().tan())),
            "asin" => {
                Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.asin().to_degrees()))
            }
            "acos" => {
                Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.acos().to_degrees()))
            }
            "atan" => {
                Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.atan().to_degrees()))
            }
            "atan2" => Ok(PdValue::Number(
                self.eval_pos_arg(args, 0)?
                    .as_f64()?
                    .atan2(self.eval_pos_arg(args, 1)?.as_f64()?)
                    .to_degrees(),
            )),
            "floor" => Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.floor())),
            "ceil" => Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.ceil())),
            "round" => Ok(PdValue::Number(self.eval_pos_arg(args, 0)?.as_f64()?.round())),
            "formula" => {
                let mut params = Vec::new();
                let mut body = None;
                for a in args {
                    if a.name.as_deref() == Some("is") {
                        body = Some(a.value.clone());
                    } else if a.name.is_none()
                        && let Expr::Ident(p) = &a.value
                    {
                        params.push(p.clone());
                    }
                }
                let body = body.ok_or("formula requires `is:` expression")?;
                Ok(PdValue::Formula { params, body })
            }
            // Point list generators
            "row" => {
                let from = self
                    .eval_named_opt(args, "from")?
                    .ok_or("row requires `from:`")?
                    .as_point2()?;
                let to =
                    self.eval_named_opt(args, "to")?.ok_or("row requires `to:`")?.as_point2()?;
                let count =
                    self.eval_named_opt(args, "count")?.ok_or("row requires `count:`")?.as_f64()?
                        as usize;
                let mut pts = Vec::with_capacity(count);
                for i in 0..count {
                    let t = if count <= 1 { 0.0 } else { i as f64 / (count - 1) as f64 };
                    pts.push(PdValue::List(vec![
                        PdValue::Number(from[0] + (to[0] - from[0]) * t),
                        PdValue::Number(from[1] + (to[1] - from[1]) * t),
                    ]));
                }
                Ok(PdValue::List(pts))
            }
            "grid" => {
                let center = self
                    .eval_named_opt(args, "center")?
                    .map(|v| v.as_point2())
                    .transpose()?
                    .unwrap_or([0.0, 0.0]);
                let count = self
                    .eval_named_opt(args, "count")?
                    .ok_or("grid requires `count:`")?
                    .as_point2()?;
                let step = self
                    .eval_named_opt(args, "step")?
                    .ok_or("grid requires `step:`")?
                    .as_point2()?;
                let nx = count[0].round().max(1.0) as usize;
                let ny = count[1].round().max(1.0) as usize;
                let mut pts = Vec::with_capacity(nx * ny);
                for iy in 0..ny {
                    for ix in 0..nx {
                        let x = center[0] + (ix as f64 - (nx - 1) as f64 * 0.5) * step[0];
                        let y = center[1] + (iy as f64 - (ny - 1) as f64 * 0.5) * step[1];
                        pts.push(PdValue::List(vec![PdValue::Number(x), PdValue::Number(y)]));
                    }
                }
                Ok(PdValue::List(pts))
            }
            "ring" => {
                let center = self
                    .eval_named_opt(args, "center")?
                    .map(|v| v.as_point2())
                    .transpose()?
                    .unwrap_or([0.0, 0.0]);
                let r = if let Some(d) = self.eval_named_opt(args, "d")? {
                    d.as_f64()? * 0.5
                } else if let Some(r) = self.eval_named_opt(args, "r")? {
                    r.as_f64()?
                } else {
                    return Err("ring requires `d:` or `r:`".into());
                };
                let count =
                    self.eval_named_opt(args, "count")?.ok_or("ring requires `count:`")?.as_f64()?
                        as usize;
                let start = self
                    .eval_named_opt(args, "start")?
                    .and_then(|v| v.as_f64().ok())
                    .unwrap_or(0.0);
                let step = self
                    .eval_named_opt(args, "step")?
                    .and_then(|v| v.as_f64().ok())
                    .unwrap_or(360.0 / count.max(1) as f64);
                let mut pts = Vec::with_capacity(count);
                for i in 0..count {
                    let a = (start + step * i as f64).to_radians();
                    pts.push(PdValue::List(vec![
                        PdValue::Number(center[0] + r * a.cos()),
                        PdValue::Number(center[1] + r * a.sin()),
                    ]));
                }
                Ok(PdValue::List(pts))
            }
            "mirrored" => {
                let pts = self.eval_pos_arg(args, 0)?.as_points2()?;
                let across = self.eval_named_opt(args, "across")?;
                let mode = match across {
                    Some(PdValue::String(ref s)) => s.as_str(),
                    _ => "both",
                };
                let mut out = Vec::new();
                for &[x, y] in &pts {
                    out.push([x, y]);
                    if matches!(mode, "y" | "yz" | "both") && x.abs() > 1e-9 {
                        out.push([-x, y]);
                    }
                    if matches!(mode, "x" | "xz" | "both") && y.abs() > 1e-9 {
                        out.push([x, -y]);
                    }
                    if mode == "both" && x.abs() > 1e-9 && y.abs() > 1e-9 {
                        out.push([-x, -y]);
                    }
                }
                Ok(PdValue::List(
                    out.into_iter()
                        .map(|[x, y]| PdValue::List(vec![PdValue::Number(x), PdValue::Number(y)]))
                        .collect(),
                ))
            }
            "placed" => {
                let pts = self.eval_pos_arg(args, 0)?.as_points2()?;
                let on_expr = args
                    .iter()
                    .find(|a| a.name.as_deref() == Some("on"))
                    .map(|a| a.value.clone())
                    .ok_or("placed requires `on:` plane")?;
                let frame = self.resolve_frame_expr(&on_expr)?;
                Ok(PdValue::List(
                    pts.into_iter()
                        .map(|[x, y]| {
                            let w = frame.to_world([x, y, 0.0]);
                            PdValue::List(vec![
                                PdValue::Number(w[0]),
                                PdValue::Number(w[1]),
                                PdValue::Number(w[2]),
                            ])
                        })
                        .collect(),
                ))
            }
            "scaled" => {
                let pts = self.eval_pos_arg(args, 0)?.as_points2()?;
                let by = self.eval_named_opt(args, "by")?.ok_or("scaled requires `by:`")?;
                let (sx, sy) = match by {
                    PdValue::Number(s) => (s, s),
                    PdValue::List(ref items) if items.len() >= 2 => {
                        (items[0].as_f64()?, items[1].as_f64()?)
                    }
                    other => {
                        return Err(format!(
                            "scaled `by:` expects number or [sx, sy], got {other:?}"
                        ));
                    }
                };
                Ok(PdValue::List(
                    pts.into_iter()
                        .map(|[x, y]| {
                            PdValue::List(vec![PdValue::Number(x * sx), PdValue::Number(y * sy)])
                        })
                        .collect(),
                ))
            }
            "plot" => {
                let var = match args.first().map(|a| &a.value) {
                    Some(Expr::Ident(v)) => v.clone(),
                    _ => return Err("plot first arg must be loop variable name".into()),
                };
                let from =
                    self.eval_named_opt(args, "from")?.ok_or("plot requires `from:`")?.as_f64()?;
                let to = self.eval_named_opt(args, "to")?.ok_or("plot requires `to:`")?.as_f64()?;
                let count =
                    self.eval_named_opt(args, "count")?.ok_or("plot requires `count:`")?.as_f64()?
                        as usize;
                let at_expr = args
                    .iter()
                    .find(|a| a.name.as_deref() == Some("at"))
                    .map(|a| a.value.clone())
                    .ok_or("plot requires `at:`")?;
                let saved = self.vars.get(&var).cloned();
                let mut pts = Vec::with_capacity(count);
                for i in 0..count {
                    let t = if count <= 1 {
                        from
                    } else {
                        from + (to - from) * (i as f64 / (count - 1) as f64)
                    };
                    self.vars.insert(var.clone(), PdValue::Number(t));
                    pts.push(self.eval_expr(&at_expr)?);
                }
                if let Some(prev) = saved {
                    self.vars.insert(var, prev);
                } else {
                    self.vars.remove(&var);
                }
                Ok(PdValue::List(pts))
            }
            // 2D Sketch primitives
            "rect" => {
                let w = self.eval_pos_arg(args, 0)?.as_f64()?;
                let h = self.eval_pos_arg(args, 1)?.as_f64()?;
                let center = self
                    .eval_named_opt(args, "center")?
                    .map(|v| v.as_point2())
                    .transpose()?
                    .unwrap_or([0.0, 0.0]);
                let corner = self
                    .eval_named_opt(args, "corner")?
                    .and_then(|v| v.as_f64().ok())
                    .unwrap_or(0.0);
                let turn =
                    self.eval_named_opt(args, "turn")?.and_then(|v| v.as_f64().ok()).unwrap_or(0.0);
                Ok(PdValue::Shape2D(Shape2D::from_rounded_rect(center, w, h, corner, turn)))
            }
            "circle" => {
                let r = if let Some(d) = self.eval_named_opt(args, "d")? {
                    d.as_f64()? * 0.5
                } else if let Some(r) = self.eval_named_opt(args, "r")? {
                    r.as_f64()?
                } else {
                    self.eval_pos_arg(args, 0)?.as_f64()? * 0.5
                };
                let center = self
                    .eval_named_opt(args, "center")?
                    .map(|v| v.as_point2())
                    .transpose()?
                    .unwrap_or([0.0, 0.0]);
                Ok(PdValue::Shape2D(Shape2D::from_circle(center, r)))
            }
            "ellipse" => {
                let w = self.eval_pos_arg(args, 0)?.as_f64()?;
                let h = self.eval_pos_arg(args, 1)?.as_f64()?;
                let center = self
                    .eval_named_opt(args, "center")?
                    .map(|v| v.as_point2())
                    .transpose()?
                    .unwrap_or([0.0, 0.0]);
                let segs = 48;
                let pts = (0..segs)
                    .map(|i| {
                        let a = 2.0 * PI * i as f64 / segs as f64;
                        [center[0] + w * 0.5 * a.cos(), center[1] + h * 0.5 * a.sin()]
                    })
                    .collect();
                Ok(PdValue::Shape2D(Shape2D::from_loop(pts)))
            }
            "ngon" => {
                let sides = self.eval_pos_arg(args, 0)?.as_f64()?.round().max(3.0) as usize;
                let r = if let Some(across) = self.eval_named_opt(args, "across")? {
                    across.as_f64()? * 0.5 / (PI / sides as f64).cos()
                } else if let Some(d) = self.eval_named_opt(args, "d")? {
                    d.as_f64()? * 0.5
                } else if let Some(r) = self.eval_named_opt(args, "r")? {
                    r.as_f64()?
                } else {
                    10.0
                };
                let center = self
                    .eval_named_opt(args, "center")?
                    .map(|v| v.as_point2())
                    .transpose()?
                    .unwrap_or([0.0, 0.0]);
                Ok(PdValue::Shape2D(Shape2D::from_loop(make_circle_2d(center, r, sides))))
            }
            "polygon" | "spline" => {
                let pts = self.eval_pos_arg(args, 0)?.as_points2()?;
                Ok(PdValue::Shape2D(Shape2D::from_loop(pts)))
            }
            "slot" => {
                let from = self
                    .eval_named_opt(args, "from")?
                    .ok_or("slot requires `from:`")?
                    .as_point2()?;
                let to =
                    self.eval_named_opt(args, "to")?.ok_or("slot requires `to:`")?.as_point2()?;
                let width = self
                    .eval_named_opt(args, "width")?
                    .ok_or("slot requires `width:`")?
                    .as_f64()?;
                let end_w = self
                    .eval_named_opt(args, "end_width")?
                    .and_then(|v| v.as_f64().ok())
                    .unwrap_or(width);
                Ok(PdValue::Shape2D(Shape2D::from_loop(make_slot_2d(
                    from,
                    to,
                    width * 0.5,
                    end_w * 0.5,
                ))))
            }
            "gear" => {
                let teeth = self.eval_pos_arg(args, 0)?.as_f64()?.round().max(6.0) as usize;
                let module = self
                    .eval_named_opt(args, "module")?
                    .and_then(|v| v.as_f64().ok())
                    .unwrap_or(2.0);
                Ok(PdValue::Shape2D(Shape2D::from_loop(make_gear_2d(teeth, module))))
            }
            // 2D shape transforms
            "move" => {
                let s = match self.eval_pos_arg(args, 0)? {
                    PdValue::Shape2D(s) => s,
                    other => return Err(format!("move expects a 2D shape, got {other:?}")),
                };
                let by =
                    self.eval_named_opt(args, "by")?.ok_or("move requires `by:`")?.as_point2()?;
                Ok(PdValue::Shape2D(s.translate(by[0], by[1])))
            }
            "turn" => {
                let s = match self.eval_pos_arg(args, 0)? {
                    PdValue::Shape2D(s) => s,
                    other => return Err(format!("turn expects a 2D shape, got {other:?}")),
                };
                let deg = self.eval_pos_arg(args, 1)?.as_f64()?;
                Ok(PdValue::Shape2D(s.rotate(deg)))
            }
            "mirror" => {
                let s = match self.eval_pos_arg(args, 0)? {
                    PdValue::Shape2D(s) => s,
                    other => return Err(format!("mirror expects a 2D shape, got {other:?}")),
                };
                let across = self.eval_named_opt(args, "across")?;
                let at =
                    self.eval_named_opt(args, "at")?.and_then(|v| v.as_f64().ok()).unwrap_or(0.0);
                let flip_x =
                    matches!(across, Some(PdValue::String(ref k)) if k == "y" || k == "yz");
                Ok(PdValue::Shape2D(if flip_x {
                    s.transform(|p| [2.0 * at - p[0], p[1]])
                } else {
                    s.transform(|p| [p[0], 2.0 * at - p[1]])
                }))
            }
            "spin" => {
                let s = match self.eval_pos_arg(args, 0)? {
                    PdValue::Shape2D(s) => s,
                    other => return Err(format!("spin expects a 2D shape, got {other:?}")),
                };
                let count =
                    self.eval_named_opt(args, "count")?.ok_or("spin requires `count:`")?.as_f64()?
                        as usize;
                let step = self
                    .eval_named_opt(args, "step")?
                    .and_then(|v| v.as_f64().ok())
                    .unwrap_or(360.0 / count.max(1) as f64);
                let mut out = Shape2D { add_loops: Vec::new(), sub_loops: Vec::new() };
                for i in 0..count {
                    let copy = s.rotate(step * i as f64);
                    out = out.union_with(&copy);
                }
                Ok(PdValue::Shape2D(out))
            }
            "repeat" => {
                let s = match self.eval_pos_arg(args, 0)? {
                    PdValue::Shape2D(s) => s,
                    other => return Err(format!("repeat expects a 2D shape, got {other:?}")),
                };
                let pts = self
                    .eval_named_opt(args, "at")?
                    .ok_or("repeat requires `at:`")?
                    .as_points2()?;
                let mut out = Shape2D { add_loops: Vec::new(), sub_loops: Vec::new() };
                for pt in pts {
                    out = out.union_with(&s.translate(pt[0], pt[1]));
                }
                Ok(PdValue::Shape2D(out))
            }
            // Edge selector: `edges(foot.top, wall, concave)`
            "edges" => {
                let mut faces_a = None;
                let mut faces_b = None;
                let mut filter = None;
                let near = self.eval_named_opt(args, "near")?.map(|v| v.as_point3()).transpose()?;
                for arg in args {
                    if arg.name.is_some() {
                        continue;
                    }
                    match self.eval_expr(&arg.value)? {
                        PdValue::Face(sel) => {
                            if faces_a.is_none() {
                                faces_a = Some(sel);
                            } else {
                                faces_b = Some(sel);
                            }
                        }
                        PdValue::Feature(fname) => {
                            let sel = FaceSelection {
                                feature_bounds: self.features.get(&fname).map(|r| r.bounds),
                                dir: "all".into(),
                                near: None,
                            };
                            if faces_a.is_none() {
                                faces_a = Some(sel);
                            } else {
                                faces_b = Some(sel);
                            }
                        }
                        PdValue::String(s) => filter = Some(s),
                        _ => {}
                    }
                }
                Ok(PdValue::Edges(EdgeQuery { faces_a, faces_b, filter, near }))
            }
            other => Err(format!("unknown PartDown function `{other}`")),
        }
    }
}
