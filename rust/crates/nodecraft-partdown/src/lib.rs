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

pub use ast::{
    BinaryOp, CallArg, DEFAULT_PARTDOWN_CODE, DiagnosticSeverity, DocKind, Expr,
    PartdownDiagnostic, PartdownDoc, SketchStmt, Span, Statement, StmtKind, UnaryOp,
};
pub use parser::parse_partdown;
pub use units::{convert_unit, describe_partdown_controls, eval_const_number, lint_partdown};

#[cfg(test)]
mod tests {
    use super::*;
    use nodecraft_node_contract::ScriptControlKind;

    #[test]
    fn parses_shelf_bracket_and_extracts_controls() {
        let doc = parse_partdown(DEFAULT_PARTDOWN_CODE).expect("shelf bracket parses");
        assert_eq!(doc.version, 2);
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
