//! Sketch: a 2D sketch document solved into a typed [`SketchOutput`].
//!
//! The sketch is a generator: it publishes its solved output for the overlay
//! and downstream features, and its Part carries the same sketch value. It has
//! no 3D display body (the 2D overlay owns it), so its body layout is empty.

use std::collections::BTreeMap;

use super::{BuiltinNode, NodeView, OutputKind, PartEval};
use crate::{Part, RequestIndex, SketchOutput, contract_number};

fn value_as_finite_f64(value: &serde_json::Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
        .filter(|v| v.is_finite())
}

/// Collect numeric parameters from top-level `node.values` and an optional
/// `node.values.params` object (`params` entries override top-level keys).
fn collect_sketch_params(values: &serde_json::Value) -> BTreeMap<String, f64> {
    let mut params = BTreeMap::new();
    if let Some(obj) = values.as_object() {
        for (key, value) in obj {
            if key == "sketch" || key == "params" {
                continue;
            }
            if let Some(num) = value_as_finite_f64(value) {
                params.insert(key.clone(), num);
            }
        }
        if let Some(nested) = obj.get("params").and_then(serde_json::Value::as_object) {
            for (key, value) in nested {
                if let Some(num) = value_as_finite_f64(value) {
                    params.insert(key.clone(), num);
                }
            }
        }
    }
    params
}

/// Deterministic recursive-descent evaluator for simple numeric expressions
/// (`+`, `-`, `*`, `/`, unary `-`, parentheses, literals, `$param` / `{{param}}`
/// / bare `param` identifiers).
fn eval_param_expr(expr: &str, params: &BTreeMap<String, f64>) -> Result<f64, String> {
    struct Parser<'a> {
        src: &'a [u8],
        pos: usize,
        params: &'a BTreeMap<String, f64>,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
                self.pos += 1;
            }
        }

        fn peek(&mut self) -> Option<u8> {
            self.skip_ws();
            self.src.get(self.pos).copied()
        }

        fn parse_expr(&mut self) -> Result<f64, String> {
            let mut lhs = self.parse_term()?;
            while let Some(op) = self.peek() {
                if op == b'+' || op == b'-' {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = if op == b'+' { lhs + rhs } else { lhs - rhs };
                } else {
                    break;
                }
            }
            Ok(lhs)
        }

        fn parse_term(&mut self) -> Result<f64, String> {
            let mut lhs = self.parse_unary()?;
            while let Some(op) = self.peek() {
                if op == b'*' || op == b'/' {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if op == b'/' {
                        if rhs == 0.0 {
                            return Err("division by zero in sketch expression".to_owned());
                        }
                        lhs /= rhs;
                    } else {
                        lhs *= rhs;
                    }
                } else {
                    break;
                }
            }
            Ok(lhs)
        }

        fn parse_unary(&mut self) -> Result<f64, String> {
            match self.peek() {
                Some(b'-') => {
                    self.pos += 1;
                    Ok(-self.parse_unary()?)
                }
                Some(b'+') => {
                    self.pos += 1;
                    self.parse_unary()
                }
                _ => self.parse_primary(),
            }
        }

        fn parse_primary(&mut self) -> Result<f64, String> {
            self.skip_ws();
            match self.peek() {
                Some(b'(') => {
                    self.pos += 1;
                    let val = self.parse_expr()?;
                    if self.peek() != Some(b')') {
                        return Err("unclosed '(' in sketch expression".to_owned());
                    }
                    self.pos += 1;
                    Ok(val)
                }
                Some(b'0'..=b'9' | b'.') => {
                    let start = self.pos;
                    while self.pos < self.src.len()
                        && (self.src[self.pos].is_ascii_digit() || self.src[self.pos] == b'.')
                    {
                        self.pos += 1;
                    }
                    if self.pos < self.src.len()
                        && (self.src[self.pos] == b'e' || self.src[self.pos] == b'E')
                    {
                        self.pos += 1;
                        if self.pos < self.src.len()
                            && (self.src[self.pos] == b'+' || self.src[self.pos] == b'-')
                        {
                            self.pos += 1;
                        }
                        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                            self.pos += 1;
                        }
                    }
                    let token = std::str::from_utf8(&self.src[start..self.pos])
                        .map_err(|_| "invalid UTF-8 in sketch expression".to_owned())?;
                    token
                        .parse::<f64>()
                        .map_err(|_| format!("invalid number `{token}` in sketch expression"))
                }
                Some(b'$') => {
                    self.pos += 1;
                    self.parse_ident()
                }
                Some(b'{') if self.pos + 1 < self.src.len() && self.src[self.pos + 1] == b'{' => {
                    self.pos += 2;
                    self.skip_ws();
                    let val = self.parse_ident()?;
                    self.skip_ws();
                    if self.pos + 1 < self.src.len()
                        && self.src[self.pos] == b'}'
                        && self.src[self.pos + 1] == b'}'
                    {
                        self.pos += 2;
                        Ok(val)
                    } else {
                        Err("unclosed '{{' in sketch expression".to_owned())
                    }
                }
                Some(c) if c.is_ascii_alphabetic() || c == b'_' => self.parse_ident(),
                _ => Err(format!("unexpected token in sketch expression at offset {}", self.pos)),
            }
        }

        fn parse_ident(&mut self) -> Result<f64, String> {
            let start = self.pos;
            while self.pos < self.src.len()
                && (self.src[self.pos].is_ascii_alphanumeric()
                    || self.src[self.pos] == b'_'
                    || self.src[self.pos] == b'.')
            {
                self.pos += 1;
            }
            if self.pos == start {
                return Err("expected parameter name in sketch expression".to_owned());
            }
            let name = std::str::from_utf8(&self.src[start..self.pos])
                .map_err(|_| "invalid UTF-8 in sketch parameter name".to_owned())?;
            self.params
                .get(name)
                .copied()
                .ok_or_else(|| format!("unknown sketch parameter `{name}`"))
        }
    }

    let mut parser = Parser { src: expr.as_bytes(), pos: 0, params };
    let val = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != parser.src.len() {
        return Err(format!("trailing characters in sketch expression `{expr}`"));
    }
    if !val.is_finite() {
        return Err(format!("sketch expression `{expr}` evaluated to non-finite value"));
    }
    Ok(val)
}

fn substitute_numeric_field(
    slot: &mut serde_json::Value,
    params: &BTreeMap<String, f64>,
) -> Result<(), String> {
    if let Some(expr) = slot.as_str() {
        let evaluated = eval_param_expr(expr, params)?;
        *slot = serde_json::json!(evaluated);
    }
    Ok(())
}

/// Resolve any string expressions in numeric sketch fields (`points[*].pos.{x,y}`,
/// `curves[*].r`, `constraints[*].value`) before deserializing `Sketch`.
fn resolve_sketch_json_expressions(
    sketch_value: &mut serde_json::Value,
    params: &BTreeMap<String, f64>,
) -> Result<(), String> {
    let Some(root) = sketch_value.as_object_mut() else {
        return Ok(());
    };
    if let Some(points) = root.get_mut("points").and_then(serde_json::Value::as_array_mut) {
        for point in points {
            if let Some(pos) = point.get_mut("pos").and_then(serde_json::Value::as_object_mut) {
                if let Some(x) = pos.get_mut("x") {
                    substitute_numeric_field(x, params)?;
                }
                if let Some(y) = pos.get_mut("y") {
                    substitute_numeric_field(y, params)?;
                }
            }
        }
    }
    if let Some(curves) = root.get_mut("curves").and_then(serde_json::Value::as_array_mut) {
        for curve in curves {
            if let Some(obj) = curve.as_object_mut() {
                if let Some(r) = obj.get_mut("r") {
                    substitute_numeric_field(r, params)?;
                }
                if let Some(kind) = obj.get_mut("kind").and_then(serde_json::Value::as_object_mut)
                    && let Some(r) = kind.get_mut("r")
                {
                    substitute_numeric_field(r, params)?;
                }
            }
        }
    }
    if let Some(constraints) = root.get_mut("constraints").and_then(serde_json::Value::as_array_mut)
    {
        for constraint in constraints {
            if let Some(obj) = constraint.as_object_mut() {
                if let Some(val) = obj.get_mut("value") {
                    substitute_numeric_field(val, params)?;
                }
                if let Some(kind) = obj.get_mut("kind").and_then(serde_json::Value::as_object_mut)
                    && let Some(val) = kind.get_mut("value")
                {
                    substitute_numeric_field(val, params)?;
                }
            }
        }
    }
    Ok(())
}

/// Apply optional per-point/per-curve parameter overrides and uniform 2D
/// scale/offset (`scaleX`, `scaleY`, `offsetX`, `offsetY`) from `node.values`.
fn apply_sketch_parameters(
    sketch: &mut crate::sketch::Sketch,
    values: &serde_json::Value,
    params: &BTreeMap<String, f64>,
) {
    // 1. Optional direct per-point (`<id>.x`, `<id>.y`) and per-curve (`<id>.r`,
    //    `<id>.radius`) overrides from injected parameters.
    if !params.is_empty() {
        for point in &mut sketch.points {
            if let Some(&x) = params.get(&format!("{}.x", point.id)) {
                point.pos.x = x;
            }
            if let Some(&y) = params.get(&format!("{}.y", point.id)) {
                point.pos.y = y;
            }
        }
        for curve in &mut sketch.curves {
            match &mut curve.kind {
                crate::sketch::CurveKind::Circle { r, .. }
                | crate::sketch::CurveKind::Ellipse { r, .. } => {
                    if let Some(&radius) = params
                        .get(&format!("{}.r", curve.id))
                        .or_else(|| params.get(&format!("{}.radius", curve.id)))
                        && radius > 1.0e-9
                    {
                        *r = radius;
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Uniform 2D coordinate transform from orange data wires (defaults owned
    //    by `nodecraft-node-contract` `SKETCH_FIELDS`).
    let scale_x = contract_number("sketch", values, "scaleX");
    let scale_y = contract_number("sketch", values, "scaleY");
    let offset_x = contract_number("sketch", values, "offsetX");
    let offset_y = contract_number("sketch", values, "offsetY");

    if scale_x != 1.0 || scale_y != 1.0 || offset_x != 0.0 || offset_y != 0.0 {
        for point in &mut sketch.points {
            point.pos.x = point.pos.x * scale_x + offset_x;
            point.pos.y = point.pos.y * scale_y + offset_y;
        }
        let radius_scale = (scale_x.abs() + scale_y.abs()) * 0.5;
        if radius_scale != 1.0 {
            for curve in &mut sketch.curves {
                match &mut curve.kind {
                    crate::sketch::CurveKind::Circle { r, .. }
                    | crate::sketch::CurveKind::Ellipse { r, .. } => {
                        *r *= radius_scale;
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Registered for the `sketch` contract id.
pub(crate) struct SketchNode;

impl BuiltinNode for SketchNode {
    fn node_types(&self) -> &'static [&'static str] {
        &["sketch"]
    }

    fn evaluate(&self, node: NodeView<'_>, ctx: &mut dyn PartEval) -> Result<Part, String> {
        let params = collect_sketch_params(node.values);
        let mut sketch: crate::sketch::Sketch = match node.values.get("sketch") {
            None | Some(serde_json::Value::Null) => crate::sketch::Sketch::default(),
            Some(value) => {
                let mut cloned = value.clone();
                resolve_sketch_json_expressions(&mut cloned, &params)?;
                serde_json::from_value(cloned).map_err(|error| format!("Sketch values: {error}"))?
            }
        };
        apply_sketch_parameters(&mut sketch, node.values, &params);
        let mut output = SketchOutput::new(sketch);
        if let Some(plane) = ctx.input_part(&["plane"])?.as_deref().and_then(Part::datum_plane) {
            let matrix = nodecraft_exact::Affine3::from_linear_translation(
                [
                    [plane.x[0], plane.y[0], plane.normal[0]],
                    [plane.x[1], plane.y[1], plane.normal[1]],
                    [plane.x[2], plane.y[2], plane.normal[2]],
                ],
                plane.origin,
            );
            output = output.with_affine(matrix);
        }
        let output = std::sync::Arc::new(output);
        ctx.publish_sketch(node, output.clone());
        Ok(Part::from_sketch(output))
    }

    fn exact_weight(&self, _node: NodeView<'_>) -> usize {
        1
    }

    fn output_kind(&self) -> OutputKind {
        OutputKind::Sketch
    }

    fn suppression_source(&self, _node: NodeView<'_>, _index: &RequestIndex<'_>) -> Option<String> {
        // A sketch is a generator: suppressing it turns it off.
        None
    }

    fn body_layout(
        &self,
        _node: NodeView<'_>,
        _inputs: &[(&str, Vec<String>)],
    ) -> Option<Vec<String>> {
        // Sketches contribute no display bodies; the overlay draws the curves.
        Some(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_protocol::Request;

    fn sketch_request() -> Request {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(-10.0, -10.0), None).expect("point a");
        let b = sketch.add_point(crate::sketch::Vec2::new(10.0, -10.0), None).expect("point b");
        let c = sketch.add_point(crate::sketch::Vec2::new(10.0, 10.0), None).expect("point c");
        let d = sketch.add_point(crate::sketch::Vec2::new(-10.0, 10.0), None).expect("point d");
        sketch.add_line_pts(a, b, None).expect("line ab");
        sketch.add_line_pts(b, c, None).expect("line bc");
        sketch.add_line_pts(c, d, None).expect("line cd");
        sketch.add_line_pts(d, a, None).expect("line da");
        serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["move"], "meshTargets": [],
            "nodes": [
                {"id": "sketch", "type": "sketch", "values": {"sketch": serde_json::to_value(&sketch).unwrap()}, "cache": {"key": "sketch"}},
                {"id": "move", "type": "translate", "values": {"z": 7.0}, "cache": {"key": "move"}}
            ],
            "connections": [{"from": "sketch", "to": "move", "in": "shape", "out": "sketch"}]
        }))
        .expect("sketch request")
    }

    /// Removing the registry entry makes this fail: the engine no longer knows
    /// the `sketch` type. The test is the entry's fail proof.
    #[test]
    fn registry_routes_sketch() {
        let builtin = crate::nodes::find("sketch").expect("sketch registered");
        assert_eq!(builtin.node_types(), &["sketch"]);
        assert_eq!(builtin.output_kind(), OutputKind::Sketch);
        let values = serde_json::json!({});
        let view = NodeView::new("s", "sketch", &values, false);
        assert_eq!(crate::nodes::output_kind(view), OutputKind::Sketch);
        assert_eq!(
            builtin.body_layout(view, &[]),
            Some(Vec::new()),
            "a sketch contributes no display body",
        );
    }

    /// Evaluating the registered node publishes the typed sketch for the
    /// overlay, and a downstream placement sees the same realised output.
    #[test]
    fn sketch_publishes_and_a_downstream_overlay_resolves_it() {
        let request = sketch_request();
        let mut eval = crate::Eval::new(&request, None);
        let part = eval.evaluate_part("sketch").expect("sketch part");
        assert_eq!(part.sketches.len(), 1);
        assert!(eval.sketches.contains_key("sketch"), "sketch was not published");

        let moved = eval.evaluate_part("move").expect("moved sketch part");
        assert_eq!(moved.sketches.len(), 1);
        let realised = moved.sketches[0].realized();
        let origin = realised.point(0.0, 0.0);
        assert!((origin[2] - 7.0).abs() < 1.0e-9, "overlay lost the translation: {origin:?}");
    }

    /// `scaleX`, `scaleY`, `offsetX`, and `offsetY` injected onto `node.values`
    /// scale and translate the resulting 2D profile coordinates (and scale
    /// circle radii by `(scaleX.abs() + scaleY.abs()) * 0.5`).
    #[test]
    fn sketch_scale_and_offset_transform_profile_coordinates() {
        let mut sketch = crate::sketch::Sketch::new();
        let a = sketch.add_point(crate::sketch::Vec2::new(-10.0, -5.0), None).expect("a");
        let b = sketch.add_point(crate::sketch::Vec2::new(10.0, -5.0), None).expect("b");
        let c = sketch.add_point(crate::sketch::Vec2::new(10.0, 5.0), None).expect("c");
        let d = sketch.add_point(crate::sketch::Vec2::new(-10.0, 5.0), None).expect("d");
        sketch.add_line_pts(a, b, None).expect("ab");
        sketch.add_line_pts(b, c, None).expect("bc");
        sketch.add_line_pts(c, d, None).expect("cd");
        sketch.add_line_pts(d, a, None).expect("da");
        // Inner circular hole of radius 2.0 centered at (0, 0).
        sketch.add_circle(crate::sketch::Vec2::ZERO, 2.0, None, None).expect("hole");

        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sketch"], "meshTargets": [],
            "nodes": [{
                "id": "sketch",
                "type": "sketch",
                "values": {
                    "sketch": serde_json::to_value(&sketch).unwrap(),
                    "scaleX": 2.0,
                    "scaleY": 3.0,
                    "offsetX": 5.0,
                    "offsetY": -4.0
                },
                "cache": {"key": "sketch"}
            }],
            "connections": []
        }))
        .expect("scaled sketch request");

        let mut eval = crate::Eval::new(&request, None);
        let part = eval.evaluate_part("sketch").expect("scaled sketch part");
        assert_eq!(part.sketches.len(), 1);
        let out = &part.sketches[0].output;
        // Original rect: [-10..10] x [-5..5] (20 x 10).
        // Scaled by (2, 3) + offset (5, -4): [-15..25] x [-19..11] (40 x 30 = 1200).
        // Circle radius 2.0 * ((2 + 3) * 0.5) = 5.0 -> area = pi * 25.
        assert_eq!(out.profiles.len(), 1);
        let expected_area = 40.0 * 30.0 - std::f64::consts::PI * 25.0;
        assert!(
            (out.profiles[0].area - expected_area).abs() < 1.0,
            "expected scaled area {expected_area}, got {}",
            out.profiles[0].area
        );
        // Check exact transformed point coordinates.
        let p_a = out.sketch.points[a].pos;
        let p_c = out.sketch.points[c].pos;
        assert!((p_a.x - -15.0).abs() < 1.0e-9 && (p_a.y - -19.0).abs() < 1.0e-9, "p_a = {p_a:?}");
        assert!((p_c.x - 25.0).abs() < 1.0e-9 && (p_c.y - 11.0).abs() < 1.0e-9, "p_c = {p_c:?}");
    }

    /// `params` expression substitution and per-entity overrides drive sketch
    /// geometry deterministically while staying backward-compatible.
    #[test]
    fn sketch_params_expressions_and_overrides() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "requestId": 1, "targets": ["sketch"], "meshTargets": [],
            "nodes": [{
                "id": "sketch",
                "type": "sketch",
                "values": {
                    "params": { "r": 6.0, "c1.r": 7.5 },
                    "half": 15.0,
                    "sketch": {
                        "points": [
                            {"id": "origin", "pos": {"x": 0.0, "y": 0.0}, "fixed": true},
                            {"id": "p1", "pos": {"x": "-$half", "y": "-$half"}},
                            {"id": "p2", "pos": {"x": "$half", "y": "-$half"}},
                            {"id": "p3", "pos": {"x": "$half", "y": "{{half}}"}},
                            {"id": "p4", "pos": {"x": "-half", "y": "half"}}
                        ],
                        "curves": [
                            {"id": "l1", "type": "line", "a": 1, "b": 2},
                            {"id": "l2", "type": "line", "a": 2, "b": 3},
                            {"id": "l3", "type": "line", "a": 3, "b": 4},
                            {"id": "l4", "type": "line", "a": 4, "b": 1},
                            {"id": "c1", "type": "circle", "c": 0, "r": "$r"}
                        ],
                        "constraints": []
                    }
                },
                "cache": {"key": "sketch"}
            }],
            "connections": []
        }))
        .expect("parametric sketch request");

        let mut eval = crate::Eval::new(&request, None);
        let part = eval.evaluate_part("sketch").expect("parametric sketch part");
        assert_eq!(part.sketches.len(), 1);
        let out = &part.sketches[0].output;
        assert_eq!(out.profiles.len(), 1);
        // 30 x 30 square minus circle of overridden radius 7.5.
        match out.sketch.curves[4].kind {
            crate::sketch::CurveKind::Circle { r, .. } => {
                assert!((r - 7.5).abs() < 1.0e-9, "expected circle radius 7.5, got {r}");
            }
            ref other => panic!("expected circle curve, got {other:?}"),
        }
        let expected_area = 900.0 - std::f64::consts::PI * 7.5 * 7.5;
        assert!(
            (out.profiles[0].area - expected_area).abs() < 2.0,
            "expected parametric area {expected_area}, got {}",
            out.profiles[0].area
        );
    }
}
