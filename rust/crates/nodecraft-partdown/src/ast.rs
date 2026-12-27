//! PartDown 1/2/3 AST types, diagnostics, and default starter template.

use serde::{Deserialize, Serialize};

/// Default PartDown 3 starter script (the parametric 6061-T6 Shelf Bracket).
pub const DEFAULT_PARTDOWN_CODE: &str = r#"partdown 3
part "Shelf bracket" {
  material "6061-T6"

  param width = 40 mm in 20..80 mm "Width"
  param depth = 60 mm in 40..120 mm "Depth of the foot"
  param height = 50 mm in 40..100 mm "Height of the wall"
  param thick = 5 mm in 3..8 mm "Thickness"
  param screw_d = 4.5 mm in 3..6 mm "Screw holes"

  sketch foot_plan on xy {
    outline = rect(width, depth, center: [0, -depth / 2])
  }
  foot = extrude(foot_plan, thick)

  sketch wall_plan on xz {
    outline = rect(width, height, center: [0, height / 2])
  }
  wall = extrude(wall_plan, thick)

  foot_screws = hole(foot.top, at: row(from: [-width / 4, -depth * 0.7], to: [width / 4, -depth * 0.7], count: 2), d: screw_d)
  wall_screw = hole(wall.front, at: [0, height * 0.7], d: screw_d)
  inner_corner = fillet(edges(foot.top, wall, concave), 4 mm)
}
"#;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiagnosticSeverity {
    Error,
    Warning,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartdownDiagnostic {
    pub line: usize,
    pub column: usize,
    pub end_column: Option<usize>,
    pub severity: DiagnosticSeverity,
    pub message: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DocKind {
    Part,
    Assembly,
}

#[derive(Clone, Debug)]
pub struct PartdownDoc {
    pub version: u32,
    pub kind: DocKind,
    pub name: String,
    pub statements: Vec<Statement>,
}

#[derive(Clone, Debug)]
pub struct Statement {
    pub span: Span,
    pub suppressed: bool,
    pub kind: StmtKind,
}

#[derive(Clone, Debug)]
pub enum StmtKind {
    Material {
        name: String,
        density_g_mm3: Option<f64>,
    },
    Color {
        target: Option<Expr>,
        hex: String,
    },
    Param {
        name: String,
        kind: String,
        /// True when `: KIND` was explicitly written in source (required for unitless params in v3).
        explicit_kind: bool,
        default: Expr,
        range: Option<(Expr, Expr)>,
        label: Option<String>,
    },
    Let {
        name: String,
        value: Expr,
    },
    Use {
        name: String,
        value: Expr,
    },
    Sketch {
        name: String,
        plane: Expr,
        at: Option<Expr>,
        body: Vec<SketchStmt>,
    },
    Frame {
        name: String,
        value: Expr,
    },
    Joint {
        name: String,
        is_close: bool,
        value: Expr,
    },
    Pose {
        name: String,
        entries: Vec<(String, Expr)>,
    },
    Check {
        expr: Expr,
    },
    Feature {
        name: String,
        value: Expr,
    },
    /// Metadata declarations (`mass`, `com`, `bought`, `made by`, `designation`,
    /// `datum`, `tolerance`, `fit`, `physics`, `arm`) preserved for tooling/export.
    Metadata {
        keyword: String,
        raw: String,
    },
}

#[derive(Clone, Debug)]
pub enum SketchStmt {
    Assign { name: String, value: Expr, span: Span },
    Keep { expr: Expr, span: Span },
}

#[derive(Clone, Debug)]
pub enum Expr {
    Number { value: f64, unit: Option<String> },
    Bool(bool),
    String(String),
    Ident(String),
    List(Vec<Expr>),
    Map(Vec<(String, Expr)>),
    Range { start: Box<Expr>, end: Box<Expr> },
    Unary { op: UnaryOp, expr: Box<Expr> },
    Binary { op: BinaryOp, left: Box<Expr>, right: Box<Expr> },
    Member { object: Box<Expr>, field: String },
    Index { object: Box<Expr>, index: Box<Expr> },
    Call { callee: Box<Expr>, args: Vec<CallArg> },
}

#[derive(Clone, Debug)]
pub struct CallArg {
    pub name: Option<String>,
    pub value: Expr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Guess,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}
