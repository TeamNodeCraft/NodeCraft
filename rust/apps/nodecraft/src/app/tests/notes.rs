//! Canvas notes in the app: selection, undo, clipboard and evaluation.

use super::*;
use nodecraft_session::{CanvasNote, GraphDefinition, NoteTextSize};

const SCREEN: egui::Rect = egui::Rect { min: egui::Pos2::ZERO, max: egui::pos2(1200.0, 800.0) };

fn box_node(id: &str, x: f64, y: f64) -> GraphNode {
    GraphNode {
        expressions: Default::default(),
        id: id.into(),
        node_type: "primitive".into(),
        values: json!({"primitiveType": "box", "length": 20.0, "width": 20.0, "height": 20.0}),
        suppressed: false,
        x,
        y,
    }
}

fn note(id: &str, x: f64, y: f64) -> CanvasNote {
    CanvasNote { text: format!("# {id}"), x, y, ..CanvasNote::centred_at(id.into(), 0.0, 0.0) }
}

/// A graph with one box and one note, and a Graph node holding the same.
fn fixture() -> GraphDocument {
    let mut document = GraphDocument::new("notes");
    document.nodes = vec![box_node("box", 0.0, 0.0)];
    document.notes = vec![note("why", 0.0, 200.0)];
    let mut feature = GraphDefinition { id: "feature".into(), ..document.root.clone() };
    feature.name = "Feature".into();
    document.definitions.push(feature);
    document.nodes.push(GraphNode {
        node_type: "graph".into(),
        values: json!({"definition": "feature", "name": "Feature", "inputs": [], "outputs": []}),
        ..box_node("graph", 400.0, 0.0)
    });
    document
}

struct Harness {
    app: NodeCraftApp,
    ctx: egui::Context,
    frame: eframe::Frame,
}

impl Harness {
    fn new(inside_graph: bool) -> Self {
        let ctx = egui::Context::default();
        egui_extras::install_image_loaders(&ctx);
        let cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let mut app = NodeCraftApp::new(&cc, None, None, false, false);
        app.open_session(Session::new(fixture()), None, "notes".to_owned());
        if inside_graph {
            app.enter_graph("graph");
            assert!(app.active_definition_view().is_some());
        }
        Self { app, ctx, frame: eframe::Frame::_new_kittest() }
    }

    fn frame(&mut self, modifiers: egui::Modifiers, events: Vec<egui::Event>) {
        self.app.logic_inner(&self.ctx, &mut self.frame);
        let mut all = vec![egui::Event::ModifiersChanged(modifiers)];
        all.extend(events);
        let input = egui::RawInput {
            screen_rect: Some(SCREEN),
            events: all,
            focused: true,
            ..Default::default()
        };
        let (app, frame) = (&mut self.app, &mut self.frame);
        let mut output = self.ctx.run_ui(input, |ui| app.ui_inner(ui, frame));
        output.textures_delta.clear();
    }

    fn settle(&mut self) {
        settle_app(&mut self.app, &self.ctx, &mut self.frame, SCREEN);
        // Let the opening fit animation finish, so positions stay put.
        std::thread::sleep(Duration::from_millis(400));
        self.frame(egui::Modifiers::NONE, Vec::new());
        self.frame(egui::Modifiers::NONE, Vec::new());
    }

    fn key(&mut self, modifiers: egui::Modifiers, key: egui::Key) {
        let event = |pressed| egui::Event::Key {
            key,
            physical_key: None,
            pressed,
            repeat: false,
            modifiers,
        };
        self.frame(modifiers, vec![event(true)]);
        self.frame(modifiers, vec![event(false)]);
    }

    /// Screen position of a graph point, from the canvas's own mapping.
    fn on_screen(&self, x: f32, y: f32) -> egui::Pos2 {
        let at = |x, y| self.app.node_editor.graph_pos(egui::pos2(x, y)).expect("canvas shown");
        let (zero, hundred) = (at(0.0, 0.0), at(100.0, 100.0));
        egui::pos2(
            (x - zero.x) / (hundred.x - zero.x) * 100.0,
            (y - zero.y) / (hundred.y - zero.y) * 100.0,
        )
    }

    fn click(&mut self, modifiers: egui::Modifiers, pos: egui::Pos2) {
        let button = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers,
        };
        self.frame(modifiers, vec![egui::Event::PointerMoved(pos)]);
        self.frame(modifiers, vec![button(true)]);
        self.frame(modifiers, vec![button(false)]);
        // Keep two clicks from becoming a double-click.
        std::thread::sleep(Duration::from_millis(350));
        self.frame(modifiers, Vec::new());
    }

    /// Press at `from`, move by `delta` in small steps, and release. `pause`
    /// is how long the pointer rests half way.
    fn drag(&mut self, from: egui::Pos2, delta: egui::Vec2, pause: Duration) {
        let modifiers = egui::Modifiers::NONE;
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers,
        };
        self.frame(modifiers, vec![egui::Event::PointerMoved(from)]);
        self.frame(modifiers, vec![button(from, true)]);
        for step in 1..=20 {
            if step == 10 {
                std::thread::sleep(pause);
            }
            let at = from + delta * (step as f32 / 20.0);
            self.frame(modifiers, vec![egui::Event::PointerMoved(at)]);
        }
        self.frame(modifiers, vec![button(from + delta, false)]);
        self.frame(modifiers, Vec::new());
    }

    fn frame_members(&self, id: &str) -> (Vec<String>, Vec<String>) {
        let group = self.document().groups.iter().find(|group| group.id == id).expect("frame");
        (group.nodes.clone(), group.notes.clone())
    }

    fn document(&self) -> &GraphDocument {
        self.app.session.as_ref().expect("session").document()
    }

    fn note(&self, id: &str) -> CanvasNote {
        self.document().notes.iter().find(|note| note.id == id).expect("note").clone()
    }

    fn notes(&self) -> Vec<&str> {
        self.document().notes.iter().map(|note| note.id.as_str()).collect()
    }

    fn selection(&self) -> (Vec<&str>, Vec<&str>) {
        let sorted = |ids: &'_ HashSet<String>| {
            let mut ids: Vec<&str> =
                ids.iter().map(|id| &*Box::leak(id.clone().into_boxed_str())).collect();
            ids.sort_unstable();
            ids
        };
        (sorted(&self.app.selected_nodes), sorted(&self.app.selected_notes))
    }

    fn evaluations(&self) -> (u64, Option<Instant>, bool, Option<String>) {
        let app = &self.app;
        (app.eval_next, app.auto_eval_due, app.mesh.is_some(), app.viewer_breakpoint.clone())
    }
}

fn ids(ids: &[&str]) -> HashSet<String> {
    ids.iter().map(|id| (*id).to_owned()).collect()
}

#[test]
fn a_gesture_is_one_undo_step_in_a_document_and_inside_a_graph() {
    for inside_graph in [false, true] {
        let mut h = Harness::new(inside_graph);
        let start = h.document().root.clone();
        let drag = |h: &mut Harness, x: f64| {
            h.app.move_nodes_and_notes(
                vec![("box".into(), x, 0.0)],
                vec![("why".into(), x, 200.0)],
                1,
            );
        };
        drag(&mut h, 10.0);
        // Longer than the window that joins ordinary edits.
        std::thread::sleep(Duration::from_millis(750));
        drag(&mut h, 20.0);
        drag(&mut h, 30.0);
        let moved = h.document().root.clone();
        assert_eq!((moved.nodes[0].x, moved.notes[0].x), (30.0, 30.0));

        for text in ["a", "ab", "abc"] {
            let typed = CanvasNote { text: text.into(), ..h.note("why") };
            h.app.apply_gesture(&[Command::SetNote { note: typed }], 2);
        }
        // A second drag straight after the first is its own step.
        drag(&mut h, 40.0);
        h.app.move_nodes_and_notes(Vec::new(), vec![("why".into(), 50.0, 200.0)], 3);
        let end = h.document().root.clone();

        h.app.undo();
        assert_eq!(h.note("why").x, 40.0, "inside_graph={inside_graph}");
        h.app.undo();
        assert_eq!((h.note("why").x, h.note("why").text), (30.0, "abc".to_owned()));
        h.app.undo();
        assert_eq!(h.document().root, moved, "all typing is one step");
        h.app.undo();
        assert_eq!(h.document().root, start, "the whole drag is one step");
        assert!(!h.app.can_undo());
        for _ in 0..4 {
            h.app.redo();
        }
        assert_eq!(h.document().root, end);
        if inside_graph {
            let parent = h.app.documents.session(&h.app.active_definition_view().unwrap().0);
            assert_eq!(parent.unwrap().document().definition("feature"), Some(&end));
        }
    }
}

#[test]
fn note_edits_never_evaluate_or_clear_a_mesh() {
    for inside_graph in [false, true] {
        let mut h = Harness::new(inside_graph);
        h.app.mesh = Some(Mesh::default());
        h.app.viewer_breakpoint = Some("box".to_owned());
        h.app.auto_eval_due = None;
        for tab in &mut h.app.tabs {
            tab.mesh = Some(Mesh::default());
        }
        let before = h.evaluations();
        let start = h.document().root.clone();

        h.app.add_note(SCREEN);
        let added = h.note("note-2");
        assert!(!added.collapsed, "new notes start open");
        for edited in [
            CanvasNote { text: "why".into(), ..added.clone() },
            CanvasNote { text_size: NoteTextSize::Large, ..added.clone() },
            CanvasNote { collapsed: true, ..added.clone() },
        ] {
            assert!(h.app.apply_commands(&[Command::SetNote { note: edited }], None));
        }
        h.app.duplicate_selected_nodes();
        assert_eq!(h.notes(), ["why", "note-2", "note-2-copy1"]);
        assert!(h.note("note-2-copy1").collapsed, "copies keep the state");
        h.app.remove_cut_selection();
        let clipboard = clipboard_payload(h.document(), &HashSet::new(), &ids(&["why"])).unwrap();
        h.app.paste_nodes(serde_json::to_string(&clipboard).unwrap(), None);
        assert_eq!(h.notes(), ["why", "note-2", "why-copy1"]);
        h.app.move_nodes_and_notes(
            vec![("box".into(), 5.0, 5.0)],
            vec![("why".into(), 5.0, 5.0)],
            9,
        );
        while h.app.can_undo() {
            h.app.undo();
        }
        assert_eq!(h.document().root, start);
        while h.app.can_redo() {
            h.app.redo();
        }
        assert_eq!(h.evaluations(), before, "inside_graph={inside_graph}");
        assert!(h.app.tabs.iter().all(|tab| tab.mesh.is_some()));

        // The same checks do notice a real edit.
        let value =
            Command::SetValue { node: "box".into(), field: "length".into(), value: json!(30.0) };
        assert!(h.app.apply_commands(&[value], None));
        assert_ne!(h.evaluations(), before);
    }
}

#[test]
fn collapsing_a_note_is_one_step_and_reopening_restores_its_size() {
    let mut h = Harness::new(false);
    let open = CanvasNote { width: 500.0, height: 300.0, ..h.note("why") };
    h.app.apply_commands(&[Command::SetNote { note: open.clone() }], None);
    let collapsed = CanvasNote { collapsed: true, ..open.clone() };
    h.app.apply_commands(&[Command::SetNote { note: collapsed.clone() }], None);
    assert_eq!(h.note("why"), collapsed);
    h.app.undo();
    assert_eq!(h.note("why"), open);
    h.app.redo();
    assert_eq!(h.note("why"), collapsed);
}

#[test]
fn notes_copy_and_paste_alone_and_with_nodes() {
    let mut document = fixture();
    document.notes.push(CanvasNote { collapsed: true, ..note("front", -100.0, 50.0) });
    let round_trip = |nodes: &HashSet<&str>, notes: &HashSet<String>| {
        let payload = clipboard_payload(&document, nodes, notes).expect("payload");
        parse_node_clipboard(&serde_json::to_string(&payload).expect("json")).expect("parse")
    };
    let pasted = |payload| {
        let origin = Some(egui::pos2(1000.0, 1000.0));
        let (commands, nodes, notes) = paste_plan(&document, payload, origin);
        let mut session = Session::new(document.clone());
        session.apply_commands(&commands).expect("paste applies");
        (session.document().clone(), nodes, notes)
    };

    let only_notes = round_trip(&HashSet::new(), &ids(&["front", "why"]));
    assert_eq!(only_notes.notes, document.notes);
    let (result, nodes, notes) = pasted(only_notes);
    assert!(nodes.is_empty());
    assert_eq!(notes, ids(&["why-copy1", "front-copy1"]));
    // The top-left of what was copied is (-100, 50); it lands on the pointer.
    let copies = &result.notes[2..];
    assert_eq!((copies[0].id.as_str(), copies[0].x, copies[0].y), ("why-copy1", 1100.0, 1150.0));
    assert_eq!(
        copies[1],
        CanvasNote { x: 1000.0, y: 1000.0, id: "front-copy1".into(), ..document.notes[1].clone() }
    );

    let (result, nodes, notes) = pasted(round_trip(&HashSet::from(["box"]), &ids(&["front"])));
    assert_eq!((nodes, notes), (ids(&["box-copy1"]), ids(&["front-copy1"])));
    let node = result.nodes.last().expect("node");
    let note = result.notes.last().expect("note");
    assert_eq!((node.x, node.y), (1100.0, 1000.0), "a node keeps its place beside the note");
    assert_eq!((note.x, note.y), (1000.0, 1050.0));

    assert!(clipboard_payload(&document, &HashSet::new(), &HashSet::new()).is_none());
}

#[test]
fn clipboard_json_from_before_notes_still_pastes() {
    let old = r#"{"nodes":[{"id":"box","type":"primitive","values":{"primitiveType":"box"},
        "suppressed":false,"x":0,"y":0}],"connections":[],"definitions":[]}"#;
    let mut h = Harness::new(false);
    h.app.paste_nodes(old.to_owned(), None);
    assert_eq!(h.selection(), (vec!["box-copy1"], vec![]));
    let payload = parse_node_clipboard(old).expect("parse");
    let written = serde_json::to_string(&payload).expect("json");
    assert!(!written.contains("notes"), "no notes means no new key: {written}");
}

#[test]
fn counts_read_as_a_sentence() {
    let words = |nodes, cables, notes| {
        describe_counts(&[(nodes, "node"), (cables, "cable"), (notes, "note")])
    };
    assert_eq!(words(1, 0, 0), "1 node");
    assert_eq!(words(2, 0, 1), "2 nodes and 1 note");
    assert_eq!(words(2, 1, 3), "2 nodes, 1 cable and 3 notes");
}

#[test]
fn undo_and_other_views_never_leave_a_missing_note_selected() {
    for inside_graph in [false, true] {
        let mut h = Harness::new(inside_graph);
        h.app.add_note(SCREEN);
        assert_eq!(h.selection(), (vec![], vec!["note-2"]));
        h.app.undo();
        assert_eq!(h.selection(), (vec![], vec![]), "inside_graph={inside_graph}");
    }
}

#[test]
fn the_delete_key_removes_notes_and_undo_brings_them_back() {
    let mut h = Harness::new(false);
    h.settle();
    let before = h.document().root.clone();
    let settled = h.evaluations();
    let (delete, undo) = (egui::Key::Backspace, egui::Key::Z);
    h.app.selected_nodes.clear();
    h.app.selected_notes = ids(&["why"]);
    h.key(egui::Modifiers::NONE, delete);
    assert_eq!((h.document().nodes.len(), h.document().notes.len()), (2, 0));
    assert_eq!(h.app.status, "Deleted 1 note");
    h.key(egui::Modifiers::COMMAND, undo);
    assert_eq!(h.document().root, before);
    assert_eq!(h.evaluations(), settled, "the viewport keeps showing what it showed");

    h.app.selected_nodes = ids(&["box"]);
    h.app.selected_notes = ids(&["why"]);
    h.key(egui::Modifiers::NONE, delete);
    assert_eq!((h.document().nodes.len(), h.document().notes.len()), (1, 0));
    assert_eq!(h.selection(), (vec![], vec![]));
    h.key(egui::Modifiers::COMMAND, undo);
    assert_eq!(h.document().notes, before.notes);
    assert_eq!(h.document().nodes.len(), before.nodes.len());
}

#[test]
fn clicks_on_the_canvas_select_notes_and_nodes() {
    let mut h = Harness::new(false);
    h.settle();
    let (none, command) = (egui::Modifiers::NONE, egui::Modifiers::COMMAND);
    let on_note = h.on_screen(140.0, 260.0);
    let on_box = h.on_screen(60.0, 20.0);
    h.click(none, on_box);
    assert_eq!(h.selection(), (vec!["box"], vec![]));
    h.click(none, on_note);
    assert_eq!(h.selection(), (vec![], vec!["why"]), "a plain click selects only the note");
    h.click(command, on_box);
    assert_eq!(h.selection(), (vec!["box"], vec!["why"]));
    h.click(command, on_note);
    assert_eq!(h.selection(), (vec!["box"], vec![]), "an additive click toggles the note");
    h.click(command, on_note);
    h.click(none, on_box);
    assert_eq!(h.selection(), (vec!["box"], vec![]), "a plain click on a node clears notes");
    h.key(command, egui::Key::A);
    assert_eq!(h.selection(), (vec!["box", "graph"], vec!["why"]));
    assert_eq!(h.app.status, "Selected 2 nodes and 1 note");
}

#[test]
fn canvas_shortcuts_stay_out_of_the_way_while_a_note_is_typed() {
    let mut h = Harness::new(false);
    h.settle();
    h.app.add_note(SCREEN);
    let graph = h.document().nodes.clone();
    let on_note = h.on_screen(0.0, 0.0);
    h.frame(egui::Modifiers::NONE, vec![egui::Event::PointerMoved(on_note)]);
    h.settle();
    assert!(h.ctx.egui_wants_keyboard_input(), "a new note is open for typing");

    for letter in ["w", "h", "y"] {
        h.frame(egui::Modifiers::NONE, vec![egui::Event::Text(letter.into())]);
    }
    h.key(egui::Modifiers::NONE, egui::Key::Backspace);
    assert_eq!(h.note("note-2").text, "wh");
    h.key(egui::Modifiers::COMMAND, egui::Key::D);
    h.key(egui::Modifiers::COMMAND, egui::Key::A);
    h.frame(egui::Modifiers::NONE, vec![egui::Event::Paste("because".into())]);
    assert_eq!(h.note("note-2").text, "because", "paste and select all act on the text");
    h.key(egui::Modifiers::COMMAND, egui::Key::A);
    h.frame(egui::Modifiers::NONE, vec![egui::Event::Cut]);
    assert_eq!(h.note("note-2").text, "");
    assert_eq!(h.notes(), ["why", "note-2"]);
    assert_eq!(h.document().nodes, graph);
    assert_eq!(h.selection(), (vec![], vec!["note-2"]));

    h.key(egui::Modifiers::NONE, egui::Key::Escape);
    h.frame(egui::Modifiers::NONE, Vec::new());
    assert!(!h.ctx.egui_wants_keyboard_input());
    h.key(egui::Modifiers::COMMAND, egui::Key::Z);
    h.key(egui::Modifiers::COMMAND, egui::Key::Z);
    assert_eq!(h.notes(), ["why"], "one step for the typing and one for the note");
}

#[test]
fn each_tab_keeps_its_own_note_selection() {
    let mut h = Harness::new(false);
    h.app.selected_nodes.clear();
    h.app.selected_notes = ids(&["why"]);
    let first = h.app.active_tab;
    h.app.enter_graph("graph");
    let graph = h.app.active_tab;
    assert_ne!(first, graph);
    assert_eq!(h.notes(), ["why"], "a Graph shows its notes as soon as it opens");
    assert_eq!(h.selection().1, Vec::<&str>::new());
    h.app.add_note(SCREEN);
    h.app.activate_tab(first);
    assert_eq!((h.selection(), h.notes()), ((vec![], vec!["why"]), vec!["why"]));
    h.app.activate_tab(graph);
    assert_eq!(h.selection(), (vec![], vec!["note-2"]));
    assert_eq!(h.notes(), ["why", "note-2"], "and still shows them after a tab switch");
}

#[test]
fn an_open_note_closes_when_another_tab_shows_a_note_with_the_same_id() {
    let mut h = Harness::new(false);
    let first = h.app.active_tab;
    h.app.enter_graph("graph");
    let graph = h.app.active_tab;
    h.app.activate_tab(first);
    h.settle();
    h.app.node_editor.edit_note("why");
    h.settle();
    assert!(h.ctx.egui_wants_keyboard_input(), "the note is open");

    h.app.activate_tab(graph);
    h.settle();
    h.frame(egui::Modifiers::NONE, vec![egui::Event::Text("x".into())]);
    assert!(!h.ctx.egui_wants_keyboard_input());
    assert_eq!(h.note("why"), note("why", 0.0, 200.0), "typing must not reach the other note");
}

#[test]
fn escape_that_closes_a_text_field_does_nothing_else() {
    let open_note = |h: &mut Harness| h.app.node_editor.edit_note("why");
    let open_search = |h: &mut Harness| {
        h.app.tool_search_open = true;
        h.app.focus_tool_search();
    };
    for open in [open_note as fn(&mut Harness), open_search] {
        let mut h = Harness::new(false);
        h.settle();
        open(&mut h);
        h.frame(egui::Modifiers::NONE, Vec::new());
        h.frame(egui::Modifiers::NONE, Vec::new());
        assert!(h.ctx.egui_wants_keyboard_input(), "a text field is open");
        h.app.editing_group = Some("frame-1".into());
        h.app.edit_target = Some("box".into());
        let modes = |h: &Harness| (h.app.editing_group.is_some(), h.app.edit_target.is_some());

        h.key(egui::Modifiers::NONE, egui::Key::Escape);
        assert!(!h.ctx.egui_wants_keyboard_input(), "Escape closed the field");
        assert_eq!(modes(&h), (true, true), "and left the app's modes alone");
        h.key(egui::Modifiers::NONE, egui::Key::Escape);
        assert_eq!(modes(&h), (false, false), "the next Escape leaves them");
    }
}

/// Longer than the window in which separate edits join into one undo step.
const PAUSE: Duration = Duration::from_millis(750);

fn frame_of(id: &str, nodes: &[&str], notes: &[&str]) -> nodecraft_session::NodeGroup {
    let names = |ids: &[&str]| ids.iter().map(|id| (*id).to_owned()).collect();
    nodecraft_session::NodeGroup {
        id: id.into(),
        name: format!("Frame {id}"),
        color: "#3b82f6".into(),
        nodes: names(nodes),
        notes: names(notes),
        x: 0.0,
        y: 0.0,
        width: 260.0,
        height: 180.0,
    }
}

fn names(ids: &[&str]) -> Vec<String> {
    ids.iter().map(|id| (*id).to_owned()).collect()
}

#[test]
fn a_frame_made_from_a_selection_holds_its_notes_until_it_or_they_are_deleted() {
    for inside_graph in [false, true] {
        let mut h = Harness::new(inside_graph);
        h.settle();
        h.app.mesh = Some(Mesh::default());
        let before = h.evaluations();
        let start = h.document().root.clone();
        h.app.selected_nodes = ids(&["box"]);
        h.app.selected_notes = ids(&["why"]);
        h.app.add_node_group(SCREEN);
        let members = (names(&["box"]), names(&["why"]));
        assert_eq!(h.frame_members("frame-1"), members);
        let framed = h.document().root.clone();

        // Deleting the note takes it out of the Frame; undo puts it back.
        h.app.selected_group = None;
        h.app.selected_nodes.clear();
        h.app.selected_notes = ids(&["why"]);
        h.key(egui::Modifiers::NONE, egui::Key::Backspace);
        assert_eq!(h.frame_members("frame-1"), (names(&["box"]), Vec::new()));
        h.key(egui::Modifiers::COMMAND, egui::Key::Z);
        assert_eq!(h.document().root, framed);

        // Deleting the Frame keeps what was in it.
        h.app.delete_frame("frame-1");
        assert_eq!(h.document().root, start);
        h.app.undo();
        assert_eq!(h.document().root, framed);
        h.app.undo();
        assert_eq!(h.document().root, start);
        assert!(!h.app.can_undo());
        h.app.redo();
        assert_eq!(h.document().root, framed);
        assert_eq!(h.evaluations(), before, "inside_graph={inside_graph}");
    }
}

#[test]
fn dragging_a_frame_with_notes_is_one_undo_step_and_never_evaluates() {
    let contents = [
        (&["box"][..], &["why"][..]),
        // A Frame that holds only notes.
        (&[], &["why"]),
        // An empty Frame moves by itself.
        (&[], &[]),
    ];
    for (nodes, notes) in contents {
        let mut h = Harness::new(false);
        let mut frame = frame_of("f", nodes, notes);
        (frame.x, frame.y) = (0.0, 400.0);
        assert!(h.app.apply_commands(&[Command::AddGroup { group: frame }], None));
        h.app.node_editor.request_fit();
        h.settle();
        let (before, start) = (h.evaluations(), h.document().root.clone());
        let bounds = |h: &Harness| {
            let document = h.document();
            nodecraft_node_canvas::canvas::group_world_bounds(&document.groups[0], document)
        };
        let from = bounds(&h);
        let header = h.on_screen(from[2] - 90.0, from[1] + 20.0);
        h.drag(header, egui::vec2(30.0, 40.0), PAUSE);
        let (to, end) = (bounds(&h), h.document().root.clone());
        assert!(to[0] > from[0] + 5.0 && to[1] > from[1] + 5.0, "{from:?} {to:?}");
        assert!((to[2] - to[0] - from[2] + from[0]).abs() < 0.1, "it moves as one piece");
        assert_eq!(end.notes[0].x != start.notes[0].x, !notes.is_empty());
        assert_eq!(end.nodes[0].x != start.nodes[0].x, !nodes.is_empty());
        h.app.undo();
        assert_eq!(h.document().root, start, "the whole drag is one step");
        h.app.redo();
        assert_eq!(h.document().root, end);
        assert_eq!(h.evaluations(), before);
    }
}

#[test]
fn dragging_a_note_into_the_edited_frame_joins_it_in_one_undo_step() {
    for inside_graph in [false, true] {
        let mut h = Harness::new(inside_graph);
        let far = CanvasNote { y: 450.0, ..h.note("why") };
        let set_up = [
            Command::AddGroup { group: frame_of("f", &["box"], &[]) },
            Command::AddGroup { group: frame_of("old", &[], &["why"]) },
            Command::SetNote { note: far },
        ];
        assert!(h.app.apply_commands(&set_up, None));
        h.app.node_editor.request_fit();
        h.settle();
        h.app.editing_group = Some("f".into());
        let (before, start) = (h.evaluations(), h.document().root.clone());
        let drag_note = |h: &mut Harness, dy: f32| {
            let note = h.note("why");
            let at = h.on_screen(note.x as f32 + 200.0, note.y as f32 + 60.0);
            let to = h.on_screen(note.x as f32 + 200.0, note.y as f32 + 60.0 + dy);
            h.drag(at, to - at, PAUSE);
        };
        drag_note(&mut h, -370.0);
        assert_eq!(h.frame_members("f"), (names(&["box"]), names(&["why"])));
        assert_eq!(h.frame_members("old"), (vec![], vec![]), "a dragged note changes Frame");
        let joined = h.document().root.clone();
        drag_note(&mut h, 370.0);
        assert_eq!(h.frame_members("f"), (names(&["box"]), vec![]));

        h.app.undo();
        assert_eq!(h.document().root, joined, "moving out and leaving is one step");
        h.app.undo();
        assert_eq!(h.document().root, start, "moving in and joining is one step");
        assert_eq!(h.evaluations(), before, "inside_graph={inside_graph}");
    }
}

#[test]
fn tidy_takes_frame_notes_along_in_one_undo_step() {
    for inside_graph in [false, true] {
        let mut h = Harness::new(inside_graph);
        let set_up = [
            Command::AddNode { node: box_node("low", 900.0, 700.0) },
            Command::AddNode { node: box_node("other", 100.0, 900.0) },
            Command::AddNote { note: note("beside", 1300.0, 720.0), index: None },
            Command::SetPosition { node: "box".into(), x: 900.0, y: 500.0 },
            Command::AddGroup { group: frame_of("f", &["box", "low"], &["beside"]) },
            Command::AddGroup { group: frame_of("next", &["other"], &[]) },
        ];
        assert!(h.app.apply_commands(&set_up, None));
        h.app.auto_eval_due = None;
        h.app.evaluate();
        h.settle();
        let (before, start) = (h.evaluations(), h.document().root.clone());

        // The Tidy button, above the minimap in the corner of the canvas.
        let corner = h.app.node_editor.panel_screen_rect().expect("canvas shown").max;
        h.click(egui::Modifiers::NONE, corner - egui::vec2(21.0, 172.6));
        assert!(h.app.layout_animation.is_some(), "the Tidy button was pressed");
        // A stall in the middle must not split the undo step.
        std::thread::sleep(PAUSE);
        h.frame(egui::Modifiers::NONE, Vec::new());
        assert!(h.app.layout_animation.is_none());

        let end = h.document().root.clone();
        let find = |graph: &GraphDefinition, id: &str| -> (f64, f64) {
            let node = graph.nodes.iter().find(|node| node.id == id).expect("node");
            (node.x, node.y)
        };
        assert_ne!(find(&start, "box"), find(&end, "box"), "Tidy moved the nodes");
        let right = |graph: &GraphDefinition| find(graph, "box").0.max(find(graph, "low").0);
        let beside = |graph: &GraphDefinition| graph.notes[1].x - right(graph);
        assert!((beside(&end) - beside(&start)).abs() < 0.1, "still beside its nodes");
        assert_eq!(end.notes[0], start.notes[0], "a note in no Frame stays");
        let [a, b] = [0, 1].map(|index| {
            let document = h.document();
            nodecraft_node_canvas::canvas::group_world_bounds(&document.groups[index], document)
        });
        let apart = |low: usize| b[low] > a[low + 2] || a[low] > b[low + 2];
        assert!(apart(0) || apart(1), "{a:?} and {b:?} do not overlap");

        h.app.undo();
        assert_eq!(h.document().root, start, "one step");
        assert_eq!(h.evaluations(), before, "inside_graph={inside_graph}");
    }
}

#[test]
fn converting_a_frame_moves_its_notes_into_the_graph() {
    for inside_graph in [false, true] {
        let mut h = Harness::new(inside_graph);
        let covering = CanvasNote { height: 700.0, ..note("tall", 0.0, -300.0) };
        let set_up = [
            Command::AddNote { note: covering.clone(), index: Some(0) },
            Command::AddNote { note: note("out", 500.0, 0.0), index: None },
            Command::AddGroup { group: frame_of("f", &["box"], &["why", "tall"]) },
        ];
        assert!(h.app.apply_commands(&set_up, None));
        std::thread::sleep(PAUSE);
        let start = h.document().root.clone();
        h.app.convert_frame_to_graph("f");
        assert_eq!(h.notes(), ["out"], "only the Frame's notes left");
        assert!(h.document().groups.is_empty());
        let made = h.document().definitions.last().expect("definition").clone();
        assert_eq!(made.notes, [covering.clone(), h_note(&start, "why")], "same place and order");
        let place = |id: &str| made.nodes.iter().find(|node| node.id == id).expect("node").clone();
        assert_eq!((place("box").x, place("box").y), (0.0, 0.0));
        let (note_top, note_bottom) = (covering.y, covering.y + covering.height);
        assert!(place("in").y + f64::from(NODE_HEIGHT) < note_top, "no port is under a note");
        assert!(place("out").y > note_bottom);

        h.app.undo();
        assert_eq!(h.document().root.notes, start.notes, "inside_graph={inside_graph}");
        assert_eq!(h.document().groups, start.groups);
        assert_eq!(h.document().nodes.len(), start.nodes.len());
        if let Some((parent, _)) = h.app.active_definition_view() {
            let parent = h.app.documents.session(&parent).expect("parent").document();
            assert_eq!(parent.definition("feature"), Some(&start));
        }
    }
}

fn h_note(graph: &GraphDefinition, id: &str) -> CanvasNote {
    graph.notes.iter().find(|note| note.id == id).expect("note").clone()
}

#[test]
fn control_commands_leave_a_frames_notes_alone() {
    let mut h = Harness::new(false);
    let group = frame_of("f", &["box"], &["why"]);
    assert!(h.app.apply_commands(&[Command::AddGroup { group }], None));
    let reply = h.app.execute_control_command(control_server::Command::UpsertFrame {
        id: Some("f".into()),
        name: None,
        color: None,
        nodes: names(&["graph"]),
    });
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert_eq!(h.frame_members("f"), (names(&["graph"]), names(&["why"])));
    h.app.execute_control_command(control_server::Command::Batch(vec![
        json!({"op": "frame", "id": "f", "nodes": ["box", "graph"]}),
    ]));
    assert_eq!(h.frame_members("f"), (names(&["box", "graph"]), names(&["why"])));

    // Replacing the project keeps overlapping Frames apart, notes included.
    let mut document = fixture();
    document.groups = vec![frame_of("a", &["box"], &["why"]), frame_of("b", &["graph"], &[])];
    document.nodes[1].x = 330.0;
    let gap = |document: &GraphDocument| {
        let [a, b] = [0, 1].map(|index| {
            nodecraft_node_canvas::canvas::group_world_bounds(&document.groups[index], document)
        });
        b[0] - a[2]
    };
    assert!(gap(&document) < 0.0, "the fixture overlaps");
    let value = serde_json::to_value(&document).expect("json");
    h.app.execute_control_command(control_server::Command::ReplaceProject(value));
    assert!(gap(h.document()) > 0.0);
    let to_note = |document: &GraphDocument| document.notes[0].x - document.nodes[0].x;
    assert!((to_note(h.document()) - to_note(&document)).abs() < 1e-6);
}

#[test]
fn the_frame_inspector_lists_notes_by_title_and_removes_them() {
    let mut document = fixture();
    let long = "A title that is much too long for the narrow inspector to show in full";
    document.notes[0].text = format!("## {long}\n\nbody");
    document.notes.push(CanvasNote { text: String::new(), ..note("blank", 0.0, 0.0) });
    let group = frame_of("f", &["box"], &["blank", "why", "deleted"]);
    let titles = note_titles(&document, &group.notes);
    assert_eq!(
        titles,
        [("why", long), ("blank", "Empty note")].map(|(id, title)| (id.into(), title.into()))
    );

    let ctx = egui::Context::default();
    let mut updated = None;
    let mut show = |events: Vec<egui::Event>| {
        let input = egui::RawInput { screen_rect: Some(SCREEN), events, ..Default::default() };
        let mut width = 0.0;
        let mut output = ctx.run_ui(input, |ui| {
            ui.set_max_width(260.0);
            NodeCraftApp::show_group_inspector_body(
                ui,
                group.clone(),
                &titles,
                false,
                &crate::theme::get(),
                &mut updated,
                &mut None,
                &mut None,
                &mut None,
            );
            width = ui.min_rect().width();
        });
        output.textures_delta.clear();
        assert!(width <= 260.5, "a long title is cut off, not {width} wide");
        let painted = |text: &str| -> Vec<egui::Rect> {
            let shapes = output.shapes.iter().filter_map(|clipped| match &clipped.shape {
                egui::Shape::Text(shape) if shape.galley.text().starts_with(text) => {
                    Some(shape.visual_bounding_rect())
                }
                _ => None,
            });
            shapes.collect()
        };
        (painted("A title"), painted("×"))
    };
    show(Vec::new());
    let (title, remove) = show(Vec::new());
    // One row each for the node, the titled note and the empty one.
    let ([title], [_, remove, _]) = (&title[..], &remove[..]) else {
        panic!("{title:?} {remove:?}")
    };
    assert!(title.max.x <= remove.min.x && title.y_range().contains(remove.center().y));
    let at = remove.center();
    let button = |pressed| egui::Event::PointerButton {
        pos: at,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    show(vec![egui::Event::PointerMoved(at)]);
    show(vec![button(true)]);
    show(vec![button(false)]);
    let updated = updated.expect("the note was removed");
    assert_eq!((updated.nodes, updated.notes), (names(&["box"]), names(&["blank", "deleted"])));
}

#[test]
fn the_layout_command_writes_the_new_place_of_frame_notes() {
    let mut document = fixture();
    document.groups = vec![frame_of("f", &["graph"], &["why"])];
    (document.nodes[1].x, document.nodes[1].y) = (1234.0, 777.0);
    document.connections.push(GraphConnection {
        from: "box".into(),
        to: "graph".into(),
        input: "shape".into(),
        out: "shape".into(),
    });
    let project = serde_json::to_value(&document).expect("json");
    let path =
        std::env::temp_dir().join(format!("nodecraft-layout-notes-{}.json", std::process::id()));
    std::fs::write(&path, project.to_string()).expect("write");
    crate::layout_document(Some(path.clone()), "timeline").expect("layout");
    let text = std::fs::read_to_string(&path).expect("read");
    std::fs::remove_file(&path).expect("remove the test file");
    let saved: serde_json::Value = serde_json::from_str(&text).expect("json");
    let at = |project: &serde_json::Value, item: &str| {
        let item = project["root"].pointer(item).expect("item");
        (item["x"].as_f64().expect("x"), item["y"].as_f64().expect("y"))
    };
    let (node, note) = (at(&saved, "/nodes/1"), at(&saved, "/notes/0"));
    let (old_node, old_note) = (at(&project, "/nodes/1"), at(&project, "/notes/0"));
    assert_ne!(node, old_node, "the layout moved the node");
    // Positions are saved to a tenth.
    assert!((note.0 - node.0 - (old_note.0 - old_node.0)).abs() < 0.11);
    assert!((note.1 - node.1 - (old_note.1 - old_node.1)).abs() < 0.11);
}
