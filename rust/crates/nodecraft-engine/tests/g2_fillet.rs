use serde_json::json;

#[test]
#[ignore = "upstream scx d3e9e5786 refuses multi-round G2 crease trim (row BL16)"]
fn g2_oblique_two_edge_shared_plane_fillet() {
    let req_json = json!({
        "requestId": 1,
        "tabId": "t1",
        "graphRevision": "1",
        "targets": ["fillet"],
        "nodes": [
            {"id": "solid", "type": "solid", "values": {"primitiveType": "box"}},
            {"id": "solid-copy1", "type": "solid", "values": {"primitiveType": "box"}},
            {"id": "translate", "type": "translate", "values": {
                "rx": -44.412059316937,
                "ry": 46.896723205750526,
                "rz": -35.57578274582767,
                "space": "world",
                "x": 0.0, "y": 0.0, "z": 0.0
            }},
            {"id": "boolean", "type": "boolean", "values": {"mode": "intersect"}},
            {"id": "fillet", "type": "fillet", "values": {
                "continuity": "G2",
                "edges": [
                    {"center": [-20.0, -16.227294426727426, 12.020877166812799], "id": "edge:27"},
                    {"center": [-1.048873153221212, -11.882807264364843, 20.0], "id": "edge:14"}
                ]
            }}
        ],
        "connections": [
            {"from": "solid-copy1", "to": "boolean", "in": "a", "out": "shape"},
            {"from": "solid", "to": "translate", "in": "shape", "out": "shape"},
            {"from": "translate", "to": "boolean", "in": "b", "out": "shape"},
            {"from": "boolean", "to": "fillet", "in": "shape", "out": "shape"}
        ]
    });
    let req: nodecraft_protocol::Request = serde_json::from_value(req_json).expect("parse request");
    let out = nodecraft_engine::evaluate_exact(req, nodecraft_engine::EngineCache::default(), None);
    assert!(
        out.response.node_errors.is_empty(),
        "expected oblique 2-edge G2 fillet to succeed, got errors: {:?}",
        out.response.node_errors
    );
    let part = out.exact_parts.get("fillet").expect("fillet exact part");
    assert_eq!(part.bodies.len(), 1, "expected 1 solid body");
    let body = &part.bodies[0];
    assert_eq!(body.brep.faces().count(), 14, "12 intersection planes + 2 G2 fillet faces");
}

#[test]
fn circular_oblique_two_edge_mitre_fillet() {
    let req_json = json!({
        "requestId": 1,
        "tabId": "t1",
        "graphRevision": "1",
        "targets": ["fillet"],
        "nodes": [
            {"id": "solid", "type": "solid", "values": {"primitiveType": "box"}},
            {"id": "solid-copy1", "type": "solid", "values": {"primitiveType": "box"}},
            {"id": "translate", "type": "translate", "values": {
                "rx": 25.131356454639384,
                "ry": 23.724210007100307,
                "rz": 0.0,
                "space": "world",
                "x": 0.0, "y": 0.0, "z": 0.0
            }},
            {"id": "boolean", "type": "boolean", "values": {"mode": "intersect"}},
            {"id": "fillet", "type": "fillet", "values": {
                "continuity": "",
                "cornerTurn": "mitre",
                "edges": [
                    {"center": [20.0, -5.45374425770976, 12.546445834722869], "id": "edge:20"},
                    {"center": [20.0, -20.0, 0.4460219859247294], "id": "edge:2"}
                ],
                "length": 2.0,
                "tangentChain": true
            }}
        ],
        "connections": [
            {"from": "solid-copy1", "to": "translate", "in": "shape", "out": "shape"},
            {"from": "solid", "to": "boolean", "in": "a", "out": "shape"},
            {"from": "boolean", "to": "fillet", "in": "shape", "out": "shape"},
            {"from": "translate", "to": "boolean", "in": "b", "out": "shape"}
        ]
    });
    let req: nodecraft_protocol::Request = serde_json::from_value(req_json).expect("parse request");
    let out = nodecraft_engine::evaluate_exact(req, nodecraft_engine::EngineCache::default(), None);
    assert!(
        out.response.node_errors.is_empty(),
        "expected oblique 2-edge mitre fillet to succeed, got errors: {:?}",
        out.response.node_errors
    );
    let part = out.exact_parts.get("fillet").expect("fillet exact part");
    assert_eq!(part.bodies.len(), 1, "expected 1 solid body");
    let body = &part.bodies[0];
    assert_eq!(body.brep.faces().count(), 14, "12 intersection planes + 2 circular fillet faces");
    let mut planes = 0usize;
    let mut cylinders = 0usize;
    for face in body.brep.faces() {
        match face.surface() {
            scx_surface::Surface::Plane(_) => planes += 1,
            scx_surface::Surface::Cylinder(c) => {
                assert!(
                    (c.radius().mm() - 2.0).abs() < 1e-6,
                    "expected R=2.0mm fillet cylinder, got {}",
                    c.radius().mm()
                );
                cylinders += 1;
            }
            other => panic!("unexpected surface type in circular mitre fillet: {other:?}"),
        }
    }
    assert_eq!(planes, 12, "expected 12 planar faces");
    assert_eq!(cylinders, 2, "expected 2 cylindrical fillet faces");
    for edge in body.brep.edges() {
        assert_eq!(
            edge.fins().count(),
            2,
            "expected manifold edge {:?}, got {} fins",
            edge.id(),
            edge.fins().count()
        );
    }
}

#[test]
fn g2_mixed_boss_corner_continuity() {
    let req_json = json!({
        "requestId": 1,
        "tabId": "t1",
        "graphRevision": "1",
        "targets": ["fillet"],
        "nodes": [
            {"id": "solid", "type": "solid", "values": {"length": 20.0, "primitiveType": "box", "width": 20.0}},
            {"id": "solid-copy1", "type": "solid", "values": {"primitiveType": "box"}},
            {"id": "translate", "type": "translate", "values": {
                "rx": 0.0, "ry": 0.0, "rz": 0.0,
                "space": "world",
                "x": 0.0, "y": 0.0, "z": 16.665959615710904
            }},
            {"id": "boolean", "type": "boolean", "values": {"mode": "union"}},
            {"id": "fillet", "type": "fillet", "values": {
                "continuity": "G2",
                "cornerTurn": "mitre",
                "edges": [
                    {"center": [0.0, -10.0, 20.0], "id": "edge:20"},
                    {"center": [-10.0, 0.0, 20.0], "id": "edge:23"},
                    {"center": [10.0, 0.0, 20.0], "id": "edge:21"},
                    {"center": [0.0, 10.0, 20.0], "id": "edge:22"},
                    {"center": [-20.0, 0.0, 20.0], "id": "edge:7"},
                    {"center": [10.0, 10.0, 28.332979807855452], "id": "edge:18"}
                ],
                "length": 2.0,
                "tangentChain": true
            }}
        ],
        "connections": [
            {"from": "solid-copy1", "to": "boolean", "in": "a", "out": "shape"},
            {"from": "solid", "to": "translate", "in": "shape", "out": "shape"},
            {"from": "translate", "to": "boolean", "in": "b", "out": "shape"},
            {"from": "boolean", "to": "fillet", "in": "shape", "out": "shape"}
        ]
    });
    let req: nodecraft_protocol::Request = serde_json::from_value(req_json).expect("parse request");
    let out = nodecraft_engine::evaluate_exact(req, nodecraft_engine::EngineCache::default(), None);
    assert!(out.response.node_errors.is_empty(), "errors: {:?}", out.response.node_errors);
    let part = out.exact_parts.get("fillet").expect("fillet exact part");
    assert_eq!(part.bodies.len(), 1, "expected 1 solid body");
    let body = &part.bodies[0];
    assert!(
        body.brep.faces().count() >= 20,
        "expected >= 20 faces on filleted boss, got {}",
        body.brep.faces().count()
    );
    for edge in body.brep.edges() {
        assert_eq!(
            edge.fins().count(),
            2,
            "expected manifold edge {:?}, got {} fins",
            edge.id(),
            edge.fins().count()
        );
    }
}

#[test]
fn circular_oblique_four_edge_fillet() {
    let req_json = json!({
        "requestId": 1,
        "tabId": "t1",
        "graphRevision": "1",
        "targets": ["fillet"],
        "nodes": [
            {"id": "solid", "type": "solid", "values": {"primitiveType": "box"}},
            {"id": "solid-copy1", "type": "solid", "values": {"primitiveType": "box"}},
            {"id": "translate", "type": "translate", "values": {
                "rx": 0.0,
                "ry": 49.3461521149458,
                "rz": -40.889684781257,
                "space": "world",
                "x": 0.0, "y": 0.0, "z": 0.0
            }},
            {"id": "boolean", "type": "boolean", "values": {"mode": "intersect"}},
            {"id": "fillet", "type": "fillet", "values": {
                "continuity": "",
                "edges": [
                    {"center": [7.411879388586637, -20.0, 8.928281507109965], "id": "edge:18"},
                    {"center": [-13.074387484922656, -15.1347593480285, 20.0], "id": "edge:15"},
                    {"center": [-20.0, 5.424549739833854, 10.32939473224906], "id": "edge:29"},
                    {"center": [-5.600924122468499, 4.849907961387645, 20.0], "id": "edge:17"}
                ]
            }}
        ],
        "connections": [
            {"from": "solid-copy1", "to": "boolean", "in": "a", "out": "shape"},
            {"from": "solid", "to": "translate", "in": "shape", "out": "shape"},
            {"from": "translate", "to": "boolean", "in": "b", "out": "shape"},
            {"from": "boolean", "to": "fillet", "in": "shape", "out": "shape"}
        ]
    });
    let req: nodecraft_protocol::Request = serde_json::from_value(req_json).expect("parse request");
    let out = nodecraft_engine::evaluate_exact(req, nodecraft_engine::EngineCache::default(), None);
    assert!(
        out.response.node_errors.is_empty(),
        "expected oblique 4-edge fillet to succeed (upstream PF1985), got errors: {:?}",
        out.response.node_errors
    );
    let part = out.exact_parts.get("fillet").expect("fillet exact part");
    assert_eq!(part.bodies.len(), 1, "expected 1 solid body");
    let body = &part.bodies[0];
    for edge in body.brep.edges() {
        assert_eq!(
            edge.fins().count(),
            2,
            "expected manifold edge {:?}, got {} fins",
            edge.id(),
            edge.fins().count()
        );
    }
}
