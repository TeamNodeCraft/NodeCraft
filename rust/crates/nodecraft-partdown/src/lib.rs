//! PartDown 2 parser, AST, unit converter, linter, and inspector-control extractor.
//!
//! Parses both `.part` and `.asm` PartDown 2 source files (as well as inline
//! snippets without a top-level `part { ... }` wrapper) into a structured AST
//! with 1-based line/column diagnostics and extracts `param` declarations as
//! [`nodecraft_node_contract::ScriptControl`]s for the NodeCraft inspector.

pub mod ast;
mod lexer;
mod parser;
pub mod units;
mod validate;

pub use ast::{
    BinaryOp, CallArg, DEFAULT_PARTDOWN_CODE, DiagnosticSeverity, DocKind, Expr,
    PartdownDiagnostic, PartdownDoc, SketchStmt, Span, Statement, StmtKind, UnaryOp,
};
pub use parser::parse_partdown;
pub use units::{
    UnitKind, convert_unit, describe_partdown_controls, eval_const_number, lint_partdown, unit_kind,
};

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_node_contract::ScriptControlKind;

    #[test]
    fn parses_shelf_bracket_and_extracts_controls() {
        let doc = parse_partdown(DEFAULT_PARTDOWN_CODE).expect("shelf bracket parses");
        assert_eq!(doc.version, 3);
        assert_eq!(doc.kind, DocKind::Part);
        assert_eq!(doc.name, "Shelf bracket");
        let controls = describe_partdown_controls(DEFAULT_PARTDOWN_CODE);
        assert_eq!(controls.len(), 5);
        assert_eq!(controls[0].key, "width");
        assert_eq!(controls[0].label, "Width");
        assert_eq!(controls[0].default, serde_json::json!(40.0));
        assert_eq!(controls[0].kind, ScriptControlKind::Length);
        assert_eq!(controls[0].min, Some(20.0));
        assert_eq!(controls[0].max, Some(80.0));
    }

    #[test]
    fn supports_v1_v2_v3_and_rejects_v4_and_v3_unit_errors() {
        let v1 = "partdown 1\npart \"Box\" {\n  sketch p on xy { o = rect(40, 20) }\n  b = extrude(p, 10)\n}\n";
        assert_eq!(parse_partdown(v1).expect("v1 parses").version, 1);

        let v2 = "partdown 2\npart \"Box\" {\n  param w: length = 40 in 20..80\n  sketch p on xy { o = rect(w, 20) }\n  b = extrude(p, 10)\n}\n";
        assert_eq!(parse_partdown(v2).expect("v2 parses").version, 2);

        let v3_ok = "partdown 3\npart \"Box\" {\n  param w = 40 mm in 20..80 mm \"Width\"\n  param n: count = 3 in 1..6\n  sketch p on xy { o = rect(w, 20 mm) }\n  b = extrude(p, 10 mm)\n}\n";
        let doc3 = parse_partdown(v3_ok).expect("v3 parses");
        assert_eq!(doc3.version, 3);

        let v3_bare_len = "partdown 3\npart \"Box\" {\n  sketch p on xy { o = rect(40, 20) }\n  b = extrude(p, 10)\n}\n";
        let errs = parse_partdown(v3_bare_len).expect_err("v3 must reject bare lengths");
        assert!(errs.iter().any(|e| e.message.contains("40 mm")), "{errs:?}");

        let v3_bare_param = "partdown 3\npart \"Box\" {\n  param n = 3\n}\n";
        let perrs = parse_partdown(v3_bare_param).expect_err("v3 must reject unitless param");
        assert!(perrs.iter().any(|e| e.message.contains("measures")), "{perrs:?}");

        let v4 = "partdown 4\npart \"Future\" {\n}\n";
        assert!(parse_partdown(v4).is_err(), "v4 must be refused");
    }

    #[test]
    fn parses_swing_arm_assembly() {
        let asm = r#"
partdown 2
assembly "Swing arm" {
  use post = part("post.part")
  use arm = part("arm.part", length: 90)
  joint swing = revolute(post.seat, arm.underside, limit: -90..90 deg, at: 30 deg)
  pose parked = [swing: -90 deg]
  check no_collisions()
}
"#;
        let doc = parse_partdown(asm).expect("assembly parses");
        assert_eq!(doc.kind, DocKind::Assembly);
        assert_eq!(doc.name, "Swing arm");
        assert_eq!(doc.statements.len(), 5);
    }

    #[test]
    fn unit_conversions_match_partdown_spec() {
        assert!((convert_unit(1.0, "inch").unwrap() - 25.4).abs() < 1e-9);
        assert!((convert_unit(1.0, "kg").unwrap() - 1000.0).abs() < 1e-9);
        assert!((convert_unit(std::f64::consts::PI, "rad").unwrap() - 180.0).abs() < 1e-9);
        assert!((convert_unit(200.0, "kg/m3").unwrap() - 200e-6).abs() < 1e-12);
    }

    #[test]
    fn linter_reports_syntax_errors_with_line_and_column() {
        let bad = "partdown 2\npart \"Broken\" {\n  param x: length =\n}\n";
        let diags = lint_partdown(bad);
        assert!(!diags.is_empty());
        assert_eq!(diags[0].severity, DiagnosticSeverity::Error);
        assert!(diags[0].line >= 3);
    }
}
