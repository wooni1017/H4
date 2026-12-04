use contracts::{AbortReason, ActionIntent, PaintOrderNode};

/// Outcome of the L3 front-to-back structural Z-order hit-test at `(proposed_cx, proposed_cy)`.
#[derive(Debug, Clone, PartialEq)]
pub enum ZOrderOutcome {
    Snapped {
        snapped_cx: i32,
        snapped_cy: i32,
        snapped_node_id: u64,
    },
    Aborted(AbortReason),
}

/// Computes the center `(cx, cy)` of a `PaintOrderNode`'s bounding box.
#[inline]
pub fn node_center(node: &PaintOrderNode) -> (i32, i32) {
    let cx = node.bounds.x.saturating_add((node.bounds.width / 2) as i32);
    let cy = node.bounds.y.saturating_add((node.bounds.height / 2) as i32);
    (cx, cy)
}

/// Performs a front-to-back Z-order walk of `live_z_stack` (sorted by descending `paint_order`),
/// modeling `document.elementsFromPoint(cx, cy)` and CDP `DOM.getNodeForLocation` with
/// `ignorePointerEventsNone` and `includeUserAgentShadowDOM`.
pub fn evaluate_z_order(intent: &ActionIntent, live_z_stack: &[PaintOrderNode]) -> ZOrderOutcome {
    let mut hits: Vec<(usize, &PaintOrderNode)> = live_z_stack
        .iter()
        .enumerate()
        .filter(|(_, n)| n.bounds.contains(intent.proposed_cx, intent.proposed_cy))
        .collect();

    // Sort front-to-back: highest paint_order first; break equal paint_order ties in
    // favor of interactive nodes, then later/child nodes in document order.
    hits.sort_by(|(idx_a, a), (idx_b, b)| {
        b.paint_order
            .cmp(&a.paint_order)
            .then_with(|| b.interactive.cmp(&a.interactive))
            .then_with(|| idx_b.cmp(idx_a))
    });

    // Walk front-to-back, skipping pointer-events: none passthrough layers.
    // Shadow DOM nodes (in_shadow_dom == true) participate in hit-testing.
    let topmost = hits
        .into_iter()
        .map(|(_, n)| n)
        .find(|n| !n.pointer_events_none);

    let Some(top) = topmost else {
        return ZOrderOutcome::Aborted(AbortReason::ZOrderOccluded {
            top_node_id: 0,
            expected_ref_id: intent.target_ref_id,
        });
    };

    if intent.target_ref_id != 0 {
        if top.backend_node_id != intent.target_ref_id {
            return ZOrderOutcome::Aborted(AbortReason::ZOrderOccluded {
                top_node_id: top.backend_node_id,
                expected_ref_id: intent.target_ref_id,
            });
        }
    } else if !top.interactive {
        return ZOrderOutcome::Aborted(AbortReason::ZOrderOccluded {
            top_node_id: top.backend_node_id,
            expected_ref_id: intent.target_ref_id,
        });
    }

    if !intent.expected_label.is_empty() && top.accessible_name != intent.expected_label {
        return ZOrderOutcome::Aborted(AbortReason::LabelMismatch {
            observed: top.accessible_name.clone(),
            expected: intent.expected_label.clone(),
        });
    }

    let (snapped_cx, snapped_cy) = node_center(top);
    ZOrderOutcome::Snapped {
        snapped_cx,
        snapped_cy,
        snapped_node_id: top.backend_node_id,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use contracts::{RectI32, StateFingerprint4};

    fn make_intent(cx: i32, cy: i32) -> ActionIntent {
        ActionIntent {
            target_ref_id: 0,
            expected_label: String::new(),
            proposed_cx: cx,
            proposed_cy: cy,
            t_obs_ns: 1,
            reference_fingerprint: StateFingerprint4::default(),
        }
    }

    #[test]
    fn equal_paint_order_shadow_dom_host_prefers_interactive_button() {
        let host = PaintOrderNode {
            backend_node_id: 10,
            paint_order: 20,
            bounds: RectI32 { x: 100, y: 100, width: 120, height: 40 },
            role: "div".to_string(),
            accessible_name: String::new(),
            interactive: false,
            pointer_events_none: false,
            in_shadow_dom: false,
        };
        let btn = PaintOrderNode {
            backend_node_id: 11,
            paint_order: 20,
            bounds: RectI32 { x: 100, y: 100, width: 120, height: 40 },
            role: "button".to_string(),
            accessible_name: "Save".to_string(),
            interactive: true,
            pointer_events_none: false,
            in_shadow_dom: true,
        };
        let outcome = evaluate_z_order(&make_intent(160, 120), &[host, btn]);
        assert_eq!(
            outcome,
            ZOrderOutcome::Snapped {
                snapped_cx: 160,
                snapped_cy: 120,
                snapped_node_id: 11,
            }
        );
    }

    #[test]
    fn strictly_higher_paint_order_overlay_aborts_while_pointer_events_none_passes_through() {
        let btn = PaintOrderNode {
            backend_node_id: 11,
            paint_order: 20,
            bounds: RectI32 { x: 100, y: 100, width: 120, height: 40 },
            role: "button".to_string(),
            accessible_name: "Save".to_string(),
            interactive: true,
            pointer_events_none: false,
            in_shadow_dom: false,
        };
        let overlay = PaintOrderNode {
            backend_node_id: 99,
            paint_order: 50,
            bounds: RectI32 { x: 0, y: 0, width: 1920, height: 1080 },
            role: "div".to_string(),
            accessible_name: String::new(),
            interactive: false,
            pointer_events_none: false,
            in_shadow_dom: false,
        };
        let aborted = evaluate_z_order(&make_intent(160, 120), &[btn.clone(), overlay]);
        assert_eq!(
            aborted,
            ZOrderOutcome::Aborted(AbortReason::ZOrderOccluded {
                top_node_id: 99,
                expected_ref_id: 0,
            })
        );

        let passthrough = PaintOrderNode {
            backend_node_id: 100,
            paint_order: 50,
            bounds: RectI32 { x: 0, y: 0, width: 1920, height: 1080 },
            role: "div".to_string(),
            accessible_name: String::new(),
            interactive: false,
            pointer_events_none: true,
            in_shadow_dom: false,
        };
        let snapped = evaluate_z_order(&make_intent(160, 120), &[btn, passthrough]);
        assert_eq!(
            snapped,
            ZOrderOutcome::Snapped {
                snapped_cx: 160,
                snapped_cy: 120,
                snapped_node_id: 11,
            }
        );
    }
}
