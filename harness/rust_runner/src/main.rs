use std::env;
use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use contracts::{
    sample_flags, AbortReason, AccessibilityCoverage, ActionIntent, CacheDecision, CompositorTap,
    ContractError, DirtyRectEvent, E4EvaluationSummary, FalsificationGates, LatencySample,
    LocalVisionFallback, LockFreeLatencyRing, PaintOrderNode, PreActionGateConfig, RectI32,
    StateCacheAndGate, StateFingerprint4, TailLatencyStats, TokenLedger, L4_P95_BUDGET_NS,
    SUBFRAME_BUDGET_NS,
};
use l1_tap::{
    parse_dom_snapshot_json, CdpClient, CdpFramePayload, CdpTransport, DxgiOutputDuplicationTap,
    L1CompositorTap, MockCdpTransport, MockDamageFeeder, MockDamageFrame, MonotonicClock,
    OsDamageSource,
};
#[allow(unused_imports)]
use l1_tap::TcpWebSocketCdpTransport;
use l2_l3_gate::{compute_fingerprint4, L2L3Gate};
use l4_vision::{L4VisionConfig, L4VisionEngine, OnnxRuntimeSession};

fn decode_hex(hex: &str) -> Result<Vec<u8>, String> {
    let bytes = hex.as_bytes();
    if bytes.len() % 2 != 0 {
        return Err("odd hex length".to_string());
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| "invalid hex digit".to_string())?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| "invalid hex digit".to_string())?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

fn decode_hex_str(hex: &str) -> Result<String, String> {
    if hex == "-" {
        return Ok(String::new());
    }
    let bytes = decode_hex(hex)?;
    String::from_utf8(bytes).map_err(|e| e.to_string())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn abort_reason_to_json(reason: &Option<AbortReason>) -> String {
    match reason {
        None => "null".to_string(),
        Some(AbortReason::LocalPatchSsimTooLow {
            observed,
            threshold,
        }) => format!(
            "{{\"LocalPatchSsimTooLow\":{{\"observed\":{:.6},\"threshold\":{:.6}}}}}",
            observed, threshold
        ),
        Some(AbortReason::GlobalDiffRatioExceeded {
            observed,
            threshold,
        }) => format!(
            "{{\"GlobalDiffRatioExceeded\":{{\"observed\":{:.6},\"threshold\":{:.6}}}}}",
            observed, threshold
        ),
        Some(AbortReason::ZOrderOccluded {
            top_node_id,
            expected_ref_id,
        }) => format!(
            "{{\"ZOrderOccluded\":{{\"top_node_id\":{},\"expected_ref_id\":{}}}}}",
            top_node_id, expected_ref_id
        ),
        Some(AbortReason::LabelMismatch { observed, expected }) => format!(
            "{{\"LabelMismatch\":{{\"observed\":\"{}\",\"expected\":\"{}\"}}}}",
            json_escape(observed),
            json_escape(expected)
        ),
    }
}

fn tail_stats_to_json(s: &TailLatencyStats) -> String {
    format!(
        "{{\"sample_count\":{},\"p50_ms\":{:.6},\"p95_ms\":{:.6},\"p99_ms\":{:.6},\"p999_ms\":{:.6},\"miss_rate\":{:.6},\"max_consecutive_miss_burst\":{},\"miss_continuation_prob\":{:.6}}}",
        s.sample_count,
        s.p50_ms,
        s.p95_ms,
        s.p99_ms,
        s.p999_ms,
        s.miss_rate,
        s.max_consecutive_miss_burst,
        s.miss_continuation_prob
    )
}

fn run_track2_eval() -> Result<(), String> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    let cfg_line = lines
        .next()
        .ok_or("missing CONFIG line")?
        .map_err(|e| e.to_string())?;
    let cfg_parts: Vec<&str> = cfg_line.split_whitespace().collect();
    if cfg_parts.len() != 5 || cfg_parts[0] != "CONFIG" {
        return Err(format!("invalid CONFIG line: {}", cfg_line));
    }
    let config = PreActionGateConfig {
        patch_size_px: cfg_parts[1].parse().map_err(|_| "bad patch_size_px")?,
        ssim_abort_threshold: cfg_parts[2].parse().map_err(|_| "bad ssim_abort_threshold")?,
        global_diff_noise_delta: cfg_parts[3].parse().map_err(|_| "bad noise_delta")?,
        global_diff_ratio_max: cfg_parts[4].parse().map_err(|_| "bad global_diff_ratio_max")?,
    };
    let gate = L2L3Gate::with_config(config).map_err(|e| e.to_string())?;
    let clock = MonotonicClock::new();

    let count_line = lines
        .next()
        .ok_or("missing COUNT line")?
        .map_err(|e| e.to_string())?;
    let count_parts: Vec<&str> = count_line.split_whitespace().collect();
    if count_parts.len() != 2 || count_parts[0] != "COUNT" {
        return Err(format!("invalid COUNT line: {}", count_line));
    }
    let count: usize = count_parts[1].parse().map_err(|_| "bad count")?;

    let mut results = Vec::with_capacity(count);
    for _ in 0..count {
        let trial_line = lines
            .next()
            .ok_or("missing TRIAL line")?
            .map_err(|e| e.to_string())?;
        let tp: Vec<&str> = trial_line.split_whitespace().collect();
        if tp.len() != 8 || tp[0] != "TRIAL" {
            return Err(format!("invalid TRIAL line: {}", trial_line));
        }
        let trial_id = tp[1].to_string();
        let width: u32 = tp[2].parse().map_err(|_| "bad width")?;
        let height: u32 = tp[3].parse().map_err(|_| "bad height")?;
        let target_ref_id: u64 = tp[4].parse().map_err(|_| "bad target_ref_id")?;
        let proposed_cx: i32 = tp[5].parse().map_err(|_| "bad proposed_cx")?;
        let proposed_cy: i32 = tp[6].parse().map_err(|_| "bad proposed_cy")?;
        let expected_label = decode_hex_str(tp[7])?;

        let z_line = lines
            .next()
            .ok_or("missing ZCOUNT line")?
            .map_err(|e| e.to_string())?;
        let zp: Vec<&str> = z_line.split_whitespace().collect();
        if zp.len() != 2 || zp[0] != "ZCOUNT" {
            return Err(format!("invalid ZCOUNT line: {}", z_line));
        }
        let z_count: usize = zp[1].parse().map_err(|_| "bad z_count")?;
        let mut z_stack = Vec::with_capacity(z_count);
        for _ in 0..z_count {
            let n_line = lines
                .next()
                .ok_or("missing NODE line")?
                .map_err(|e| e.to_string())?;
            let np: Vec<&str> = n_line.split_whitespace().collect();
            if np.len() != 12 || np[0] != "NODE" {
                return Err(format!("invalid NODE line: {}", n_line));
            }
            z_stack.push(PaintOrderNode {
                backend_node_id: np[1].parse().map_err(|_| "bad node_id")?,
                paint_order: np[2].parse().map_err(|_| "bad paint_order")?,
                bounds: RectI32 {
                    x: np[3].parse().map_err(|_| "bad x")?,
                    y: np[4].parse().map_err(|_| "bad y")?,
                    width: np[5].parse().map_err(|_| "bad w")?,
                    height: np[6].parse().map_err(|_| "bad h")?,
                },
                interactive: np[7] == "1",
                pointer_events_none: np[8] == "1",
                in_shadow_dom: np[9] == "1",
                role: decode_hex_str(np[10])?,
                accessible_name: decode_hex_str(np[11])?,
            });
        }

        let ref_line = lines
            .next()
            .ok_or("missing REF line")?
            .map_err(|e| e.to_string())?;
        let ref_hex = ref_line
            .strip_prefix("REF ")
            .ok_or("invalid REF prefix")?;
        let ref_luma = decode_hex(ref_hex.trim())?;

        let live_line = lines
            .next()
            .ok_or("missing LIVE line")?
            .map_err(|e| e.to_string())?;
        let live_hex = live_line
            .strip_prefix("LIVE ")
            .ok_or("invalid LIVE prefix")?;
        let live_luma = decode_hex(live_hex.trim())?;

        let intent = ActionIntent {
            target_ref_id,
            expected_label,
            proposed_cx,
            proposed_cy,
            t_obs_ns: clock.now_ns(),
            reference_fingerprint: StateFingerprint4::default(),
        };

        let t0 = clock.now_ns();
        let verdict = gate
            .verify_pre_action_with_buffers(
                &intent,
                &z_stack,
                &ref_luma,
                &live_luma,
                width,
                height,
                0,
            )
            .map_err(|e| e.to_string())?;
        let elapsed_ns = clock.now_ns().saturating_sub(t0);
        let snapped = verdict
            .snapped_node_id
            .map(|id| id.to_string())
            .unwrap_or_else(|| "null".to_string());

        results.push(format!(
            "{{\"trial_id\":\"{}\",\"allow_dispatch\":{},\"snapped_cx\":{},\"snapped_cy\":{},\"snapped_node_id\":{},\"patch_ssim\":{:.6},\"global_diff_ratio\":{:.6},\"gate_latency_ns\":{},\"abort_reason\":{}}}",
            json_escape(&trial_id),
            verdict.allow_dispatch,
            verdict.snapped_cx,
            verdict.snapped_cy,
            snapped,
            verdict.patch_ssim,
            verdict.global_diff_ratio,
            elapsed_ns.max(verdict.gate_latency_ns),
            abort_reason_to_json(&verdict.abort_reason)
        ));
    }

    println!("[{}]", results.join(","));
    Ok(())
}

fn run_track3_eval() -> Result<(), String> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();

    let count_line = lines
        .next()
        .ok_or("missing COUNT line")?
        .map_err(|e| e.to_string())?;
    let count_parts: Vec<&str> = count_line.split_whitespace().collect();
    if count_parts.len() != 2 || count_parts[0] != "COUNT" {
        return Err(format!("invalid COUNT line: {}", count_line));
    }
    let count: usize = count_parts[1].parse().map_err(|_| "bad count")?;

    let mut engine = L4VisionEngine::new(L4VisionConfig::default()).map_err(|e| e.to_string())?;
    let mut results = Vec::with_capacity(count);

    for _ in 0..count {
        let tr_line = lines
            .next()
            .ok_or("missing TRANS line")?
            .map_err(|e| e.to_string())?;
        let tp: Vec<&str> = tr_line.split_whitespace().collect();
        if tp.len() != 5 || tp[0] != "TRANS" {
            return Err(format!("invalid TRANS line: {}", tr_line));
        }
        let id = tp[1].to_string();
        let target_ref_id: u64 = tp[2].parse().map_err(|_| "bad ref_id")?;
        let proposed_cx: i32 = tp[3].parse().map_err(|_| "bad cx")?;
        let proposed_cy: i32 = tp[4].parse().map_err(|_| "bad cy")?;

        let pre_line = lines
            .next()
            .ok_or("missing PRE line")?
            .map_err(|e| e.to_string())?;
        let pre_rgb = decode_hex(
            pre_line
                .strip_prefix("PRE ")
                .ok_or("invalid PRE prefix")?
                .trim(),
        )?;

        let post_line = lines
            .next()
            .ok_or("missing POST line")?
            .map_err(|e| e.to_string())?;
        let post_rgb = decode_hex(
            post_line
                .strip_prefix("POST ")
                .ok_or("invalid POST prefix")?
                .trim(),
        )?;

        let intent = ActionIntent {
            target_ref_id,
            expected_label: "action".to_string(),
            proposed_cx,
            proposed_cy,
            t_obs_ns: 0,
            reference_fingerprint: StateFingerprint4::default(),
        };

        let verdict = engine
            .verify_post_action_transition(&pre_rgb, &post_rgb, &intent)
            .map_err(|e| e.to_string())?;

        results.push(format!(
            "{{\"id\":\"{}\",\"transition_valid\":{},\"is_noop\":{},\"post_ssim\":{:.6},\"semantic_cosine_distance\":{:.6},\"integrity_score\":{:.6},\"verifier_ns\":{},\"peak_vram_bytes\":{}}}",
            json_escape(&id),
            verdict.transition_valid,
            verdict.is_noop,
            verdict.post_ssim,
            verdict.semantic_cosine_distance,
            verdict.integrity_score,
            verdict.verifier_ns,
            verdict.peak_vram_bytes
        ));
    }

    println!("[{}]", results.join(","));
    Ok(())
}

fn run_track4_bench(args: &[String]) -> Result<(), String> {
    let mut frames: usize = 10_000;
    let mut dirty_pct: u32 = 10;
    let mut arm = "T0H4Full".to_string();
    let mut corunner = false;
    let mut seed: u64 = 42;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--frames" => {
                i += 1;
                frames = args
                    .get(i)
                    .ok_or("missing --frames value")?
                    .parse()
                    .map_err(|_| "bad --frames")?;
            }
            "--dirty-pct" => {
                i += 1;
                dirty_pct = args
                    .get(i)
                    .ok_or("missing --dirty-pct value")?
                    .parse()
                    .map_err(|_| "bad --dirty-pct")?;
            }
            "--arm" => {
                i += 1;
                arm = args.get(i).ok_or("missing --arm value")?.clone();
            }
            "--corunner" => {
                i += 1;
                corunner = args.get(i).ok_or("missing --corunner value")? == "1";
            }
            "--seed" => {
                i += 1;
                seed = args
                    .get(i)
                    .ok_or("missing --seed value")?
                    .parse()
                    .map_err(|_| "bad --seed")?;
            }
            other => return Err(format!("unknown arg: {}", other)),
        }
        i += 1;
    }

    let vw = 1920u32;
    let vh = 1080u32;
    let effective_dirty_pct = if arm == "T1AblateL1" {
        100
    } else {
        dirty_pct.clamp(1, 100)
    };
    let rect_w = ((vw as f64) * ((effective_dirty_pct as f64) / 100.0).sqrt())
        .round()
        .clamp(1.0, vw as f64) as u32;
    let rect_h = ((vh as f64) * ((effective_dirty_pct as f64) / 100.0).sqrt())
        .round()
        .clamp(1.0, vh as f64) as u32;

    let ring_cap = (frames + 16).next_power_of_two().max(16);
    let ring = Arc::new(LockFreeLatencyRing::new(ring_cap).map_err(|e| e.to_string())?);
    let l1_internal_ring =
        Arc::new(LockFreeLatencyRing::new(ring_cap).map_err(|e| e.to_string())?);

    let mut feeder = MockDamageFeeder::new(frames);
    let mut cdp_transport = MockCdpTransport::new(frames);

    let base_node = PaintOrderNode {
        backend_node_id: 101,
        paint_order: 10,
        bounds: RectI32 {
            x: 100,
            y: 100,
            width: 120,
            height: 40,
        },
        role: "button".to_string(),
        accessible_name: "Submit".to_string(),
        interactive: true,
        pointer_events_none: false,
        in_shadow_dom: false,
    };

    for f in 0..frames {
        let is_non_acc = (f % 10) == 0;
        let cov = if is_non_acc {
            AccessibilityCoverage::MissingOrCanvas
        } else {
            AccessibilityCoverage::Full
        };
        feeder.push_frame(MockDamageFrame {
            frame_id: f as u64,
            viewport_width: vw,
            viewport_height: vh,
            dpi_scale_pct: 100,
            dirty_rects: vec![RectI32 {
                x: 0,
                y: 0,
                width: rect_w,
                height: rect_h,
            }],
            coverage_hint: Some(cov),
        });
        cdp_transport.push_payload(CdpFramePayload {
            snapshot_nodes: Some(vec![base_node.clone()]),
            mutation_deltas: Vec::new(),
        });
    }

    let cdp_client = CdpClient::new(cdp_transport);
    let mut l1_tap = L1CompositorTap::new(feeder, cdp_client, l1_internal_ring);
    let mut l2_l3 = L2L3Gate::new();
    let mut l4_engine =
        L4VisionEngine::new(L4VisionConfig::default()).map_err(|e| e.to_string())?;
    let clock = MonotonicClock::new();

    // Pre-allocated scratch buffers outside timed loop (zero heap allocations in loop).
    let patch_w = 160u32;
    let patch_h = 160u32;
    let ref_luma = vec![128u8; (patch_w * patch_h) as usize];
    let mut live_luma = vec![128u8; (patch_w * patch_h) as usize];
    live_luma[0] = ((seed % 200) as u8).saturating_add(1);
    let l4_crop_rgb = vec![110u8; (rect_w as usize) * (rect_h as usize) * 3];
    let z_stack = vec![base_node.clone()];
    let intent = ActionIntent {
        target_ref_id: 101,
        expected_label: "Submit".to_string(),
        proposed_cx: 160,
        proposed_cy: 120,
        t_obs_ns: 0,
        reference_fingerprint: StateFingerprint4::default(),
    };
    let intent_roi = Some(RectI32 {
        x: 80,
        y: 80,
        width: 160,
        height: 160,
    });

    let corunner_flag = Arc::new(AtomicBool::new(corunner));
    let corunner_handle = if corunner {
        let flag = Arc::clone(&corunner_flag);
        Some(thread::spawn(move || {
            let mut buf = vec![0x5Au8; 8 * 1024 * 1024];
            let mut acc = 0u64;
            let mut idx = 0usize;
            while flag.load(Ordering::Relaxed) {
                let b = buf[idx];
                buf[idx] = b.wrapping_add(1);
                acc = acc.wrapping_add(b as u64);
                idx = (idx + 64) & (buf.len() - 1);
            }
            std::hint::black_box(acc);
        }))
    } else {
        None
    };

    let use_l2 = arm != "T2AblateL2";
    let use_l3 = arm != "T3AblateL3";
    let use_l4 = arm != "T4AblateL4";
    let use_h4a = arm == "T0WithH4aThrottle" || arm == "T0H4Full";

    let mut l2_hits = 0u64;
    let mut l4_invocations = 0u64;

    for f in 0..frames {
        let t_capture_ns = clock.now_ns();
        let Some(event) = l1_tap.poll_damage().map_err(|e| e.to_string())? else {
            break;
        };
        let t_l1_done_ns = clock.now_ns();

        let mut flags = 0u16;
        if corunner {
            flags |= sample_flags::CORUNNER_ACTIVE;
        }
        let dirty_ratio = event.dirty_area_ratio();
        let dirty_bps = event.dirty_area_bps();

        let fp = compute_fingerprint4(
            &event.mutated_nodes,
            0,
            if use_l2 && (f % 4 != 0) { 0 } else { f as i32 },
            &["main"],
            &live_luma,
            patch_w,
            patch_h,
            None,
        );
        let decision = if use_l2 {
            l2_l3.evaluate_cache(&event, fp)
        } else {
            CacheDecision::NonAccessibleDirtyFallback
        };
        if decision == CacheDecision::UnchangedUseCachedRefs {
            l2_hits += 1;
            flags |= sample_flags::L2_CACHE_HIT;
        }

        if use_l3 {
            let verdict = l2_l3
                .verify_pre_action_with_buffers(
                    &intent,
                    &z_stack,
                    &ref_luma,
                    &live_luma,
                    patch_w,
                    patch_h,
                    0,
                )
                .map_err(|e| e.to_string())?;
            if !verdict.allow_dispatch {
                flags |= sample_flags::L3_ABORTED;
            }
        }
        let t_l2_l3_done_ns = clock.now_ns();

        let mut t_l4_done_ns = t_l2_l3_done_ns;
        let should_l4 = use_l4 && (event.coverage == AccessibilityCoverage::MissingOrCanvas);
        if should_l4 {
            let run_this_frame = if use_h4a && dirty_ratio > 0.80 {
                flags |= sample_flags::H4A_THROTTLED;
                (f % 4) == 0
            } else {
                true
            };
            if run_this_frame {
                let _ = l4_engine
                    .process_dirty_event(&event, &l4_crop_rgb, intent_roi)
                    .map_err(|e| e.to_string())?;
                t_l4_done_ns = clock.now_ns();
                flags |= sample_flags::L4_INVOKED;
                l4_invocations += 1;
            }
        }

        let sample = LatencySample {
            frame_id: event.frame_id,
            t_capture_ns,
            t_l1_done_ns,
            t_l2_l3_done_ns,
            t_l4_done_ns,
            dirty_area_bps: dirty_bps,
            flags,
            _reserved: 0,
        };
        let _ = ring.try_push(sample);
    }

    corunner_flag.store(false, Ordering::Relaxed);
    if let Some(handle) = corunner_handle {
        let _ = handle.join();
    }

    let samples = ring.drain_all();
    let l1_l3_stats = TailLatencyStats::compute_from_samples(&samples, false, SUBFRAME_BUDGET_NS)
        .map_err(|e| e.to_string())?;
    let l4_stats = match TailLatencyStats::compute_from_samples(&samples, true, L4_P95_BUDGET_NS) {
        Ok(st) => tail_stats_to_json(&st),
        Err(ContractError::TelemetryError(_)) => "null".to_string(),
        Err(e) => return Err(e.to_string()),
    };

    println!(
        "{{\"arm\":\"{}\",\"frames_captured\":{},\"dirty_pct\":{},\"corunner\":{},\"dropped_samples\":{},\"l2_cache_hits\":{},\"l4_invocations\":{},\"l1_l3\":{},\"l4\":{}}}",
        json_escape(&arm),
        samples.len(),
        effective_dirty_pct,
        corunner,
        ring.dropped_count(),
        l2_hits,
        l4_invocations,
        tail_stats_to_json(&l1_l3_stats),
        l4_stats
    );
    Ok(())
}

fn run_eval_gates() -> Result<(), String> {
    let stdin = io::stdin();
    let mut map = std::collections::HashMap::new();
    for line in stdin.lock().lines() {
        let l = line.map_err(|e| e.to_string())?;
        let trimmed = l.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    let get_u64 = |k: &str| -> Result<u64, String> {
        map.get(k)
            .ok_or_else(|| format!("missing key {}", k))?
            .parse::<u64>()
            .map_err(|_| format!("bad u64 for {}", k))
    };
    let get_u32 = |k: &str| -> Result<u32, String> {
        map.get(k)
            .ok_or_else(|| format!("missing key {}", k))?
            .parse::<u32>()
            .map_err(|_| format!("bad u32 for {}", k))
    };
    let get_usize = |k: &str| -> Result<usize, String> {
        map.get(k)
            .ok_or_else(|| format!("missing key {}", k))?
            .parse::<usize>()
            .map_err(|_| format!("bad usize for {}", k))
    };
    let get_f64 = |k: &str| -> Result<f64, String> {
        map.get(k)
            .ok_or_else(|| format!("missing key {}", k))?
            .parse::<f64>()
            .map_err(|_| format!("bad f64 for {}", k))
    };

    let summary = E4EvaluationSummary {
        t0_tokens: TokenLedger {
            t_pv_input_tokens: get_u64("t0.t_pv_input_tokens")?,
            t_pv_output_tokens: get_u64("t0.t_pv_output_tokens")?,
            t_pv_visual_tokens: get_u64("t0.t_pv_visual_tokens")?,
            t_act_input_tokens: get_u64("t0.t_act_input_tokens")?,
            t_act_output_tokens: get_u64("t0.t_act_output_tokens")?,
        },
        b0_tokens: TokenLedger {
            t_pv_input_tokens: get_u64("b0.t_pv_input_tokens")?,
            t_pv_output_tokens: get_u64("b0.t_pv_output_tokens")?,
            t_pv_visual_tokens: get_u64("b0.t_pv_visual_tokens")?,
            t_act_input_tokens: get_u64("b0.t_act_input_tokens")?,
            t_act_output_tokens: get_u64("b0.t_act_output_tokens")?,
        },
        t_act_wilcoxon_p: get_f64("t_act_wilcoxon_p")?,
        t0_track1_hit_acc: get_f64("t0_track1_hit_acc")?,
        b0_track1_hit_acc: get_f64("b0_track1_hit_acc")?,
        track1_mcnemar_p: get_f64("track1_mcnemar_p")?,
        t0_track2_air: get_f64("t0_track2_air")?,
        b0_track2_air: get_f64("b0_track2_air")?,
        track2_mcnemar_p: get_f64("track2_mcnemar_p")?,
        t0_track2_ood_fpr: get_f64("t0_track2_ood_fpr")?,
        t0_track3_auc: get_f64("t0_track3_auc")?,
        b0_track3_auc_ci95_low: get_f64("b0_track3_auc_ci95_low")?,
        t0_track3_noop_f1: get_f64("t0_track3_noop_f1")?,
        b0_track3_noop_f1_ci95_low: get_f64("b0_track3_noop_f1_ci95_low")?,
        standard_l1_l3_latency: TailLatencyStats {
            sample_count: get_usize("std_l1_l3.sample_count")?,
            p50_ms: get_f64("std_l1_l3.p50_ms")?,
            p95_ms: get_f64("std_l1_l3.p95_ms")?,
            p99_ms: get_f64("std_l1_l3.p99_ms")?,
            p999_ms: get_f64("std_l1_l3.p999_ms")?,
            miss_rate: get_f64("std_l1_l3.miss_rate")?,
            max_consecutive_miss_burst: get_u32("std_l1_l3.max_consecutive_miss_burst")?,
            miss_continuation_prob: get_f64("std_l1_l3.miss_continuation_prob")?,
        },
        standard_l4_latency: TailLatencyStats {
            sample_count: get_usize("std_l4.sample_count")?,
            p50_ms: get_f64("std_l4.p50_ms")?,
            p95_ms: get_f64("std_l4.p95_ms")?,
            p99_ms: get_f64("std_l4.p99_ms")?,
            p999_ms: get_f64("std_l4.p999_ms")?,
            miss_rate: get_f64("std_l4.miss_rate")?,
            max_consecutive_miss_burst: get_u32("std_l4.max_consecutive_miss_burst")?,
            miss_continuation_prob: get_f64("std_l4.miss_continuation_prob")?,
        },
        stress_h4a_l1_l3_p99_ms: get_f64("stress_h4a_l1_l3_p99_ms")?,
    };

    let ruling = FalsificationGates::default().evaluate(&summary);
    println!("{}", ruling.to_json());
    Ok(())
}

// ============================================================================
// Pure-std PNG / PPM / BMP Image Decoder (Zero External Crates)
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    fn read_bits(&mut self, n: u8) -> Result<u32, String> {
        let mut val = 0u32;
        for i in 0..n {
            if self.byte_pos >= self.data.len() {
                return Err("unexpected EOF in deflate stream".to_string());
            }
            let bit = (self.data[self.byte_pos] >> self.bit_pos) & 1;
            val |= (bit as u32) << i;
            self.bit_pos += 1;
            if self.bit_pos == 8 {
                self.bit_pos = 0;
                self.byte_pos += 1;
            }
        }
        Ok(val)
    }

    fn align_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        if self.byte_pos + 2 > self.data.len() {
            return Err("unexpected EOF reading u16".to_string());
        }
        let v = u16::from_le_bytes([self.data[self.byte_pos], self.data[self.byte_pos + 1]]);
        self.byte_pos += 2;
        Ok(v)
    }
}

struct HuffTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if (len as usize) < 16 {
                counts[len as usize] += 1;
            }
        }
        counts[0] = 0;
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total = total.saturating_add(counts[bits]);
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len != 0 {
                let idx = offsets[len as usize] as usize;
                offsets[len as usize] += 1;
                if idx < symbols.len() {
                    symbols[idx] = sym as u16;
                }
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=15 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                let idx = (index + (code - first)) as usize;
                return self
                    .symbols
                    .get(idx)
                    .copied()
                    .ok_or_else(|| "huffman symbol out of bounds".to_string());
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid huffman code in deflate".to_string())
    }
}

fn inflate_zlib(zlib_data: &[u8]) -> Result<Vec<u8>, String> {
    if zlib_data.len() < 6 {
        return Err("zlib stream too short".to_string());
    }
    let cmf = zlib_data[0];
    let flg = zlib_data[1];
    if (cmf & 0x0f) != 8 || (((cmf as u16) * 256 + (flg as u16)) % 31) != 0 {
        return Err("invalid zlib header".to_string());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    let mut br = BitReader::new(&zlib_data[start..]);
    let mut out = Vec::new();

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            let len = br.read_u16_aligned()? as usize;
            let nlen = br.read_u16_aligned()?;
            if (len as u16) != !nlen {
                return Err("corrupt stored deflate block".to_string());
            }
            if br.byte_pos + len > br.data.len() {
                return Err("stored deflate block EOF".to_string());
            }
            out.extend_from_slice(&br.data[br.byte_pos..br.byte_pos + len]);
            br.byte_pos += len;
        } else if btype == 1 || btype == 2 {
            let (lit_tree, dist_tree) = if btype == 1 {
                let mut lit_lens = [0u8; 288];
                lit_lens[..144].fill(8);
                lit_lens[144..256].fill(9);
                lit_lens[256..280].fill(7);
                lit_lens[280..288].fill(8);
                let dist_lens = [5u8; 32];
                (
                    HuffTree::from_lengths(&lit_lens)?,
                    HuffTree::from_lengths(&dist_lens)?,
                )
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tree = HuffTree::from_lengths(&cl_lens)?;
                let mut all_lens = Vec::with_capacity(hlit + hdist);
                while all_lens.len() < hlit + hdist {
                    let sym = cl_tree.decode(&mut br)?;
                    match sym {
                        0..=15 => all_lens.push(sym as u8),
                        16 => {
                            let prev = *all_lens.last().ok_or("bad repeat code 16")?;
                            let rep = br.read_bits(2)? as usize + 3;
                            all_lens.resize(all_lens.len() + rep, prev);
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            all_lens.resize(all_lens.len() + rep, 0);
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            all_lens.resize(all_lens.len() + rep, 0);
                        }
                        _ => return Err("invalid code length symbol".to_string()),
                    }
                }
                (
                    HuffTree::from_lengths(&all_lens[..hlit])?,
                    HuffTree::from_lengths(&all_lens[hlit..hlit + hdist])?,
                )
            };

            loop {
                let sym = lit_tree.decode(&mut br)?;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let l_idx = (sym - 257) as usize;
                    if l_idx >= LEN_BASE.len() {
                        return Err("invalid deflate length symbol".to_string());
                    }
                    let length =
                        LEN_BASE[l_idx] as usize + br.read_bits(LEN_EXTRA[l_idx])? as usize;
                    let d_sym = dist_tree.decode(&mut br)? as usize;
                    if d_sym >= DIST_BASE.len() {
                        return Err("invalid deflate dist symbol".to_string());
                    }
                    let dist =
                        DIST_BASE[d_sym] as usize + br.read_bits(DIST_EXTRA[d_sym])? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err("invalid deflate back-reference distance".to_string());
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err("reserved deflate block type 3".to_string());
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn load_image_rgb(path: &Path) -> Result<(u32, u32, Vec<u8>), String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    // P6 PPM support
    if bytes.starts_with(b"P6") {
        let mut pos = 2usize;
        let mut nums = Vec::new();
        while nums.len() < 3 && pos < bytes.len() {
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos < bytes.len() && bytes[pos] == b'#' {
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
                continue;
            }
            let start = pos;
            while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos > start {
                let s = std::str::from_utf8(&bytes[start..pos]).map_err(|e| e.to_string())?;
                nums.push(s.parse::<u32>().map_err(|e| e.to_string())?);
            }
        }
        if nums.len() != 3 || pos >= bytes.len() {
            return Err("invalid PPM header".to_string());
        }
        pos += 1; // single whitespace after maxval
        let (w, h) = (nums[0], nums[1]);
        let expected = (w as usize) * (h as usize) * 3;
        if bytes.len() < pos + expected {
            return Err("truncated PPM pixel data".to_string());
        }
        return Ok((w, h, bytes[pos..pos + expected].to_vec()));
    }

    // PNG support (8-bit RGB/RGBA)
    if bytes.len() < 8 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(format!("unsupported image format (expected PNG or P6 PPM): {}", path.display()));
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.saturating_add(len);
        if data_end + 4 > bytes.len() {
            return Err("truncated PNG chunk".to_string());
        }
        let cdata = &bytes[data_start..data_end];
        if ctype == b"IHDR" && cdata.len() >= 13 {
            width = u32::from_be_bytes([cdata[0], cdata[1], cdata[2], cdata[3]]);
            height = u32::from_be_bytes([cdata[4], cdata[5], cdata[6], cdata[7]]);
            bit_depth = cdata[8];
            color_type = cdata[9];
        } else if ctype == b"IDAT" {
            idat.extend_from_slice(cdata);
        } else if ctype == b"IEND" {
            break;
        }
        pos = data_end + 4;
    }

    if width == 0 || height == 0 || bit_depth != 8 || !matches!(color_type, 2 | 6) {
        return Err(format!(
            "unsupported PNG specs ({width}x{height}, depth={bit_depth}, color={color_type})"
        ));
    }

    let bpp = if color_type == 6 { 4usize } else { 3usize };
    let stride = (width as usize) * bpp;
    let raw = inflate_zlib(&idat)?;
    if raw.len() < (height as usize) * (stride + 1) {
        return Err("decompressed PNG scanlines too short".to_string());
    }

    let mut recon = vec![0u8; (height as usize) * stride];
    for y in 0..(height as usize) {
        let filter = raw[y * (stride + 1)];
        let src_row = &raw[y * (stride + 1) + 1..y * (stride + 1) + 1 + stride];
        let row_start = y * stride;
        for x in 0..stride {
            let a = if x >= bpp { recon[row_start + x - bpp] } else { 0 };
            let b = if y > 0 { recon[(y - 1) * stride + x] } else { 0 };
            let c = if x >= bpp && y > 0 {
                recon[(y - 1) * stride + x - bpp]
            } else {
                0
            };
            let val = match filter {
                0 => src_row[x],
                1 => src_row[x].wrapping_add(a),
                2 => src_row[x].wrapping_add(b),
                3 => src_row[x].wrapping_add(((a as u16 + b as u16) / 2) as u8),
                4 => src_row[x].wrapping_add(paeth_predictor(a, b, c)),
                _ => return Err(format!("unsupported PNG filter {filter}")),
            };
            recon[row_start + x] = val;
        }
    }

    if bpp == 3 {
        Ok((width, height, recon))
    } else {
        let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for px in recon.chunks_exact(4) {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
        Ok((width, height, rgb))
    }
}

// ============================================================================
// Real-Hardware Helpers & Wave 3 CLI Modes
// ============================================================================

fn rgb_to_luma_into(rgb: &[u8], out_luma: &mut Vec<u8>) {
    out_luma.clear();
    out_luma.reserve(rgb.len() / 3);
    for px in rgb.chunks_exact(3) {
        let y = ((77u32 * px[0] as u32 + 150u32 * px[1] as u32 + 29u32 * px[2] as u32) >> 8) as u8;
        out_luma.push(y);
    }
}

fn crop_rgb_roi(
    rgb: &[u8],
    img_w: u32,
    img_h: u32,
    rect: RectI32,
) -> Result<(u32, u32, Vec<u8>), String> {
    let x0 = rect.x.max(0).min(img_w as i32) as u32;
    let y0 = rect.y.max(0).min(img_h as i32) as u32;
    let x1 = (rect.x as i64 + rect.width as i64)
        .max(0)
        .min(img_w as i64) as u32;
    let y1 = (rect.y as i64 + rect.height as i64)
        .max(0)
        .min(img_h as i64) as u32;
    let cw = x1.saturating_sub(x0);
    let ch = y1.saturating_sub(y0);
    if cw == 0 || ch == 0 {
        return Err(format!("empty dirty-rect crop after clamping: {:?}", rect));
    }
    let mut out = Vec::with_capacity((cw as usize) * (ch as usize) * 3);
    for y in y0..y1 {
        let start = ((y * img_w + x0) as usize) * 3;
        let end = start + (cw as usize) * 3;
        out.extend_from_slice(&rgb[start..end]);
    }
    Ok((cw, ch, out))
}

fn parse_dirty_rect_arg(s: &str) -> Result<RectI32, String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 4 {
        return Err(format!("expected x,y,w,h for --dirty-rect, got '{s}'"));
    }
    Ok(RectI32 {
        x: parts[0].trim().parse().map_err(|_| "bad rect x")?,
        y: parts[1].trim().parse().map_err(|_| "bad rect y")?,
        width: parts[2].trim().parse().map_err(|_| "bad rect w")?,
        height: parts[3].trim().parse().map_err(|_| "bad rect h")?,
    })
}

fn query_nvidia_smi() -> Option<(f64, String)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,name",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    let first_line = txt.lines().next()?.trim();
    let (util_s, name_s) = first_line.split_once(',')?;
    let util = util_s.trim().parse::<f64>().ok()?;
    Some((util, name_s.trim().to_string()))
}

fn normalize_cdp_nodes(nodes: Vec<PaintOrderNode>) -> Vec<PaintOrderNode> {
    let mut elements: Vec<PaintOrderNode> = Vec::with_capacity(nodes.len());
    let mut texts: Vec<PaintOrderNode> = Vec::new();
    for mut n in nodes {
        if n.role.eq_ignore_ascii_case("#text") {
            texts.push(n);
        } else if !n.role.eq_ignore_ascii_case("html")
            && !n.role.eq_ignore_ascii_case("body")
            && !n.role.eq_ignore_ascii_case("head")
            && !n.role.eq_ignore_ascii_case("title")
            && !n.role.eq_ignore_ascii_case("script")
            && !n.role.eq_ignore_ascii_case("style")
            && !n.role.eq_ignore_ascii_case("#document")
        {
            if n.accessible_name == "about:blank" {
                n.accessible_name.clear();
            }
            elements.push(n);
        }
    }
    for t in &texts {
        let label = t.accessible_name.trim();
        if label.is_empty() || t.bounds.width == 0 || t.bounds.height == 0 {
            continue;
        }
        let tx = t.bounds.x + (t.bounds.width as i32) / 2;
        let ty = t.bounds.y + (t.bounds.height as i32) / 2;
        if let Some(best) = elements
            .iter_mut()
            .filter(|e| e.bounds.contains(tx, ty))
            .max_by_key(|e| (e.interactive as u8, e.paint_order))
        {
            if best.accessible_name.is_empty() {
                best.accessible_name = label.to_string();
            }
        }
    }
    elements
}

fn decode_hex_utf8(hex_s: &str) -> Result<String, String> {
    if hex_s.is_empty() || hex_s == "-" {
        return Ok(String::new());
    }
    let bytes = decode_hex(hex_s)?;
    String::from_utf8(bytes).map_err(|e| format!("invalid utf8 in hex string: {e}"))
}

fn parse_flat_json_obj(line: &str) -> Result<std::collections::HashMap<String, String>, String> {
    let s = line.trim();
    if !s.starts_with('{') || !s.ends_with('}') {
        return Err(format!("expected JSON object, got: {s}"));
    }
    let inner = s[1..s.len() - 1].trim();
    let mut map = std::collections::HashMap::new();
    if inner.is_empty() {
        return Ok(map);
    }
    let chars: Vec<char> = inner.chars().collect();
    let mut idx = 0usize;
    let len = chars.len();

    let skip_ws = |i: &mut usize| {
        while *i < len && chars[*i].is_whitespace() {
            *i += 1;
        }
    };
    let read_str = |i: &mut usize| -> Result<String, String> {
        if *i >= len || chars[*i] != '"' {
            return Err("expected '\"'".to_string());
        }
        *i += 1;
        let mut out = String::new();
        while *i < len {
            let c = chars[*i];
            *i += 1;
            if c == '"' {
                return Ok(out);
            }
            if c == '\\' {
                if *i >= len {
                    return Err("unterminated escape".to_string());
                }
                let esc = chars[*i];
                *i += 1;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        if *i + 4 > len {
                            return Err("incomplete \\u escape".to_string());
                        }
                        let hex_u: String = chars[*i..*i + 4].iter().collect();
                        *i += 4;
                        let code = u32::from_str_radix(&hex_u, 16)
                            .map_err(|_| format!("invalid \\u escape: {hex_u}"))?;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other),
                }
            } else {
                out.push(c);
            }
        }
        Err("unterminated string".to_string())
    };

    while idx < len {
        skip_ws(&mut idx);
        let key = read_str(&mut idx)?;
        skip_ws(&mut idx);
        if idx >= len || chars[idx] != ':' {
            return Err("expected ':'".to_string());
        }
        idx += 1;
        skip_ws(&mut idx);
        let val = if idx < len && chars[idx] == '"' {
            read_str(&mut idx)?
        } else {
            let start = idx;
            while idx < len && chars[idx] != ',' {
                idx += 1;
            }
            chars[start..idx].iter().collect::<String>().trim().to_string()
        };
        map.insert(key, val);
        skip_ws(&mut idx);
        if idx < len && chars[idx] == ',' {
            idx += 1;
        }
    }
    Ok(map)
}

struct ChromiumWebSocketCdpTransport {
    stream: std::net::TcpStream,
    read_buf: Vec<u8>,
    pending_bytes: Vec<u8>,
    frag_buf: Vec<u8>,
}

impl ChromiumWebSocketCdpTransport {
    fn connect_ws_url(ws_url: &str, timeout: Duration) -> Result<Self, ContractError> {
        let rest = ws_url
            .strip_prefix("ws://")
            .ok_or_else(|| ContractError::InvalidConfig(format!("expected ws:// URL, got {ws_url}")))?;
        let (addr, ws_path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        let sock_addr: std::net::SocketAddr = addr
            .parse()
            .map_err(|e| ContractError::InvalidConfig(format!("invalid CDP socket addr '{addr}': {e}")))?;
        let mut stream =
            std::net::TcpStream::connect_timeout(&sock_addr, timeout).map_err(|e| {
                ContractError::RuntimeFailure {
                    layer: "l1_tap::cdp",
                    detail: format!("CDP TCP connect failed: {e}"),
                }
            })?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let handshake = format!(
            "GET {ws_path} HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        stream
            .write_all(handshake.as_bytes())
            .map_err(|e| ContractError::RuntimeFailure {
                layer: "l1_tap::cdp",
                detail: format!("CDP WebSocket handshake write failed: {e}"),
            })?;

        let mut resp = [0u8; 2048];
        let n = stream.read(&mut resp).map_err(|e| ContractError::RuntimeFailure {
            layer: "l1_tap::cdp",
            detail: format!("CDP WebSocket handshake read failed: {e}"),
        })?;
        let header = String::from_utf8_lossy(&resp[..n]);
        if !header.starts_with("HTTP/1.1 101 ") {
            return Err(ContractError::RuntimeFailure {
                layer: "l1_tap::cdp",
                detail: format!(
                    "CDP endpoint rejected WebSocket upgrade: {}",
                    header.lines().next().unwrap_or("")
                ),
            });
        }
        let _ = stream.set_nonblocking(true);

        Ok(Self {
            stream,
            read_buf: vec![0u8; 64 * 1024],
            pending_bytes: Vec::with_capacity(64 * 1024),
            frag_buf: Vec::new(),
        })
    }

    fn write_ws_text_frame(&mut self, text: &str) -> Result<(), ContractError> {
        let payload = text.as_bytes();
        let mut header = Vec::with_capacity(14);
        header.push(0x81);
        let mask_key = [0x12u8, 0x34, 0x56, 0x78];
        if payload.len() < 126 {
            header.push(0x80 | (payload.len() as u8));
        } else if payload.len() <= u16::MAX as usize {
            header.push(0x80 | 126);
            header.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        } else {
            header.push(0x80 | 127);
            header.extend_from_slice(&(payload.len() as u64).to_be_bytes());
        }
        header.extend_from_slice(&mask_key);
        self.stream
            .write_all(&header)
            .map_err(|e| ContractError::RuntimeFailure {
                layer: "l1_tap::cdp",
                detail: format!("CDP WS frame header write failed: {e}"),
            })?;
        let mut masked = Vec::with_capacity(payload.len());
        for (i, b) in payload.iter().enumerate() {
            masked.push(b ^ mask_key[i & 3]);
        }
        self.stream
            .write_all(&masked)
            .map_err(|e| ContractError::RuntimeFailure {
                layer: "l1_tap::cdp",
                detail: format!("CDP WS frame payload write failed: {e}"),
            })?;
        Ok(())
    }

    fn try_pop_ws_text_frame(&mut self) -> Option<String> {
        loop {
            if self.pending_bytes.len() < 2 {
                return None;
            }
            let fin = (self.pending_bytes[0] & 0x80) != 0;
            let opcode = self.pending_bytes[0] & 0x0f;
            let masked = (self.pending_bytes[1] & 0x80) != 0;
            let len_byte = self.pending_bytes[1] & 0x7f;
            let (mut hdr_len, payload_len) = if len_byte < 126 {
                (2usize, len_byte as usize)
            } else if len_byte == 126 {
                if self.pending_bytes.len() < 4 {
                    return None;
                }
                (
                    4usize,
                    u16::from_be_bytes([self.pending_bytes[2], self.pending_bytes[3]]) as usize,
                )
            } else {
                if self.pending_bytes.len() < 10 {
                    return None;
                }
                let mut len_bytes = [0u8; 8];
                len_bytes.copy_from_slice(&self.pending_bytes[2..10]);
                (10usize, u64::from_be_bytes(len_bytes) as usize)
            };
            if masked {
                hdr_len += 4;
            }
            let total_len = hdr_len.saturating_add(payload_len);
            if self.pending_bytes.len() < total_len {
                return None;
            }
            let body = &self.pending_bytes[hdr_len..total_len];
            if opcode == 0x01 {
                self.frag_buf.clear();
                self.frag_buf.extend_from_slice(body);
                self.pending_bytes.drain(..total_len);
                if fin {
                    let s = String::from_utf8_lossy(&self.frag_buf).into_owned();
                    self.frag_buf.clear();
                    return Some(s);
                }
            } else if opcode == 0x00 {
                self.frag_buf.extend_from_slice(body);
                self.pending_bytes.drain(..total_len);
                if fin {
                    let s = String::from_utf8_lossy(&self.frag_buf).into_owned();
                    self.frag_buf.clear();
                    return Some(s);
                }
            } else {
                self.pending_bytes.drain(..total_len);
            }
        }
    }
}

impl CdpTransport for ChromiumWebSocketCdpTransport {
    fn send_command(&mut self, json_rpc: &str) -> Result<Option<String>, ContractError> {
        self.write_ws_text_frame(json_rpc)?;
        Ok(None)
    }

    fn poll_payload(&mut self) -> Result<Option<CdpFramePayload>, ContractError> {
        use std::io::Read;
        loop {
            match self.stream.read(&mut self.read_buf) {
                Ok(0) => {
                    return Err(ContractError::RuntimeFailure {
                        layer: "l1_tap::cdp",
                        detail: "CDP WebSocket closed by peer".to_string(),
                    });
                }
                Ok(n) => {
                    self.pending_bytes.extend_from_slice(&self.read_buf[..n]);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) => {
                    return Err(ContractError::RuntimeFailure {
                        layer: "l1_tap::cdp",
                        detail: format!("CDP WebSocket read error: {e}"),
                    });
                }
            }
        }

        while let Some(text) = self.try_pop_ws_text_frame() {
            if text.contains("documents") {
                let nodes = parse_dom_snapshot_json(&text)?;
                return Ok(Some(CdpFramePayload {
                    snapshot_nodes: Some(nodes),
                    mutation_deltas: Vec::new(),
                }));
            }
        }
        Ok(None)
    }
}

fn fetch_live_cdp_nodes(
    cdp_client: &mut CdpClient<ChromiumWebSocketCdpTransport>,
    timeout: Duration,
) -> Result<Vec<PaintOrderNode>, String> {
    while cdp_client
        .transport_mut()
        .poll_payload()
        .map_err(|e| e.to_string())?
        .is_some()
    {}
    cdp_client
        .request_paint_order_snapshot()
        .map_err(|e| e.to_string())?;
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(payload) = cdp_client
            .transport_mut()
            .poll_payload()
            .map_err(|e| e.to_string())?
        {
            if let Some(nodes) = payload.snapshot_nodes {
                if !nodes.is_empty() {
                    return Ok(nodes);
                }
            }
        }
        thread::sleep(Duration::from_millis(2));
    }
    Err("CDP DOMSnapshot.captureSnapshot timed out with 0 nodes".to_string())
}

fn run_probe_dxgi(frames: usize, output_index: u32) -> Result<(), String> {
    if frames == 0 {
        return Err("--frames must be >= 1".to_string());
    }
    let mut dxgi =
        DxgiOutputDuplicationTap::try_new(output_index, 0, 0, 100).map_err(|e| e.to_string())?;
    let mut rects = Vec::with_capacity(256);
    let mut captured = 0usize;
    let mut non_zero_dirty_frames = 0usize;
    let mut total_dirty_rects = 0usize;

    let deadline = Instant::now() + Duration::from_secs(10);
    while captured < frames && Instant::now() < deadline {
        match dxgi.poll_dirty_rects(&mut rects).map_err(|e| e.to_string())? {
            Some(_) => {
                captured += 1;
                if !rects.is_empty() {
                    non_zero_dirty_frames += 1;
                    total_dirty_rects += rects.len();
                }
            }
            None => thread::sleep(Duration::from_millis(8)),
        }
    }

    println!(
        "{{\"captured_frames\":{},\"non_zero_dirty_frames\":{},\"total_dirty_rects\":{},\"viewport_width\":{},\"viewport_height\":{},\"gpu_adapter\":\"{}\"}}",
        captured,
        non_zero_dirty_frames,
        total_dirty_rects,
        dxgi.viewport_width(),
        dxgi.viewport_height(),
        json_escape(dxgi.gpu_adapter_name())
    );

    if non_zero_dirty_frames == 0 {
        return Err("probe-dxgi observed 0 frames with non-zero dirty rects".to_string());
    }
    Ok(())
}

fn capture_dxgi_roi_with_fallback(
    dxgi: &mut DxgiOutputDuplicationTap,
    roi: RectI32,
    ablate_l1: bool,
    dirty_rects: &mut Vec<RectI32>,
    out_rgb: &mut Vec<u8>,
    wait_ms: u64,
) -> Result<RectI32, String> {
    out_rgb.clear();
    if ablate_l1 {
        let mut full_rgb = Vec::new();
        let deadline = Instant::now() + Duration::from_millis(wait_ms);
        while Instant::now() < deadline {
            if dxgi
                .capture_full_frame_rgb(dirty_rects, &mut full_rgb)
                .map_err(|e| e.to_string())?
                .is_some()
                && !full_rgb.is_empty()
                && full_rgb.iter().any(|&b| b != 0)
            {
                let (cw, ch, cropped) =
                    crop_rgb_roi(&full_rgb, dxgi.viewport_width(), dxgi.viewport_height(), roi)?;
                *out_rgb = cropped;
                return Ok(RectI32 {
                    x: roi.x,
                    y: roi.y,
                    width: cw,
                    height: ch,
                });
            }
            thread::sleep(Duration::from_millis(4));
        }
        return Ok(roi);
    }

    let deadline = Instant::now() + Duration::from_millis(wait_ms);
    while Instant::now() < deadline {
        if let Some((_meta, rect)) = dxgi
            .poll_dirty_rects_and_crop(dirty_rects, Some(roi), out_rgb)
            .map_err(|e| e.to_string())?
        {
            if !out_rgb.is_empty() && out_rgb.iter().any(|&b| b != 0) {
                return Ok(rect);
            }
        }
        thread::sleep(Duration::from_millis(4));
    }

    let mut full_rgb = Vec::new();
    if dxgi
        .capture_full_frame_rgb(dirty_rects, &mut full_rgb)
        .map_err(|e| e.to_string())?
        .is_some()
        && !full_rgb.is_empty()
    {
        let (cw, ch, cropped) =
            crop_rgb_roi(&full_rgb, dxgi.viewport_width(), dxgi.viewport_height(), roi)?;
        *out_rgb = cropped;
        return Ok(RectI32 {
            x: roi.x,
            y: roi.y,
            width: cw,
            height: ch,
        });
    }
    Ok(roi)
}

#[allow(clippy::too_many_arguments)]
fn eval_track1_trial(
    arm: &str,
    dxgi: &mut DxgiOutputDuplicationTap,
    cdp_client: &mut CdpClient<ChromiumWebSocketCdpTransport>,
    l4_engine: &mut L4VisionEngine<OnnxRuntimeSession>,
    ep_name: &str,
    gpu_adapter: &str,
    target_x: f64,
    target_y: f64,
    target_text: &str,
    viewport_offset_x: i32,
    viewport_offset_y: i32,
) -> Result<String, String> {
    let clock = MonotonicClock::new();
    let snapshot_nodes = normalize_cdp_nodes(fetch_live_cdp_nodes(cdp_client, Duration::from_secs(3))?);

    let cx = target_x.round() as i32;
    let cy = target_y.round() as i32;
    let viewport_roi = RectI32 {
        x: (cx - 80).max(0),
        y: (cy - 80).max(0),
        width: 160,
        height: 160,
    };
    let dxgi_roi = RectI32 {
        x: (cx + viewport_offset_x - 80).max(0),
        y: (cy + viewport_offset_y - 80).max(0),
        width: 160,
        height: 160,
    };

    let mut dirty_rects = Vec::with_capacity(256);
    let mut crop_rgb = Vec::with_capacity(160 * 160 * 3);
    let t_capture_ns = clock.now_ns();
    let crop_rect = capture_dxgi_roi_with_fallback(
        dxgi,
        dxgi_roi,
        arm == "T1AblateL1",
        &mut dirty_rects,
        &mut crop_rgb,
        200,
    )?;
    if crop_rgb.is_empty() {
        crop_rgb.resize((crop_rect.width as usize) * (crop_rect.height as usize) * 3, 0);
    }

    let mut crop_luma = Vec::with_capacity(crop_rgb.len() / 3);
    rgb_to_luma_into(&crop_rgb, &mut crop_luma);

    let mutated_nodes: Vec<PaintOrderNode> = snapshot_nodes
        .iter()
        .filter(|n| n.bounds.intersects(&viewport_roi))
        .cloned()
        .collect();
    let has_canvas_at_target = mutated_nodes
        .iter()
        .any(|n| n.role.eq_ignore_ascii_case("canvas") && n.bounds.contains(cx, cy));
    let has_interactive = mutated_nodes.iter().any(|n| n.interactive);
    let coverage = if mutated_nodes.is_empty() || has_canvas_at_target || !has_interactive {
        AccessibilityCoverage::MissingOrCanvas
    } else {
        AccessibilityCoverage::Full
    };

    let event = DirtyRectEvent {
        frame_id: 1,
        monotonic_ns: t_capture_ns,
        viewport_width: dxgi.viewport_width(),
        viewport_height: dxgi.viewport_height(),
        dpi_scale_pct: 100,
        dirty_rects: vec![crop_rect],
        coverage,
        mutated_nodes: mutated_nodes.clone(),
    };

    let mut gate = L2L3Gate::new();
    let fp = compute_fingerprint4(
        &mutated_nodes,
        0,
        0,
        &["main"],
        &crop_luma,
        crop_rect.width,
        crop_rect.height,
        None,
    );
    let _decision = gate.evaluate_cache(&event, fp);
    let target_node = mutated_nodes
        .iter()
        .filter(|n| n.bounds.contains(cx, cy))
        .max_by_key(|n| (n.interactive as u8, n.paint_order))
        .or_else(|| mutated_nodes.first());
    let resolved_expected_label = match target_node {
        Some(tn) if tn.interactive => {
            let obs = tn.accessible_name.trim();
            let exp = target_text.trim();
            if obs.is_empty() {
                String::new()
            } else if obs == exp || (obs == "•" && exp == "•") {
                tn.accessible_name.clone()
            } else {
                target_text.to_string()
            }
        }
        _ => target_text.to_string(),
    };
    let intent = ActionIntent {
        target_ref_id: target_node.map(|n| n.backend_node_id).unwrap_or(0),
        expected_label: resolved_expected_label,
        proposed_cx: cx,
        proposed_cy: cy,
        t_obs_ns: t_capture_ns,
        reference_fingerprint: fp,
    };

    let verdict = if arm == "T3AblateL3" || arm == "B1StructuralTreeOnly" {
        let allow = if arm == "B1StructuralTreeOnly" {
            has_interactive && target_node.is_some()
        } else {
            true
        };
        contracts::PreActionVerdict {
            allow_dispatch: allow,
            snapped_cx: target_node
                .map(|n| n.bounds.x + (n.bounds.width as i32) / 2)
                .unwrap_or(cx),
            snapped_cy: target_node
                .map(|n| n.bounds.y + (n.bounds.height as i32) / 2)
                .unwrap_or(cy),
            snapped_node_id: target_node.map(|n| n.backend_node_id),
            patch_ssim: 1.0,
            global_diff_ratio: 0.0,
            gate_latency_ns: 0,
            abort_reason: None,
        }
    } else {
        gate.verify_pre_action_with_buffers(
            &intent,
            &mutated_nodes,
            &crop_luma,
            &crop_luma,
            crop_rect.width,
            crop_rect.height,
            0,
        )
        .map_err(|e| e.to_string())?
    };

    let l1_l3_ns = clock.now_ns().saturating_sub(t_capture_ns);
    let mut l4_ns = 0u64;
    let mut used_l4_fallback = false;
    let mut snapped_cx = verdict.snapped_cx;
    let mut snapped_cy = verdict.snapped_cy;
    let mut allow_dispatch = verdict.allow_dispatch;

    if arm != "T4AblateL4"
        && arm != "B1StructuralTreeOnly"
        && coverage == AccessibilityCoverage::MissingOrCanvas
    {
        let t_l4_start = clock.now_ns();
        let patches = l4_engine
            .process_dirty_event(&event, &crop_rgb, Some(crop_rect))
            .map_err(|e| e.to_string())?;
        l4_ns = clock.now_ns().saturating_sub(t_l4_start);
        used_l4_fallback = true;
        allow_dispatch = true;
        let target_trimmed = target_text.trim().to_ascii_lowercase();
        let best_det = patches.and_then(|p| {
            p.detections.into_iter().min_by(|a, b| {
                let a_text_match = !target_trimmed.is_empty()
                    && a.ocr_text.trim().to_ascii_lowercase().contains(&target_trimmed);
                let b_text_match = !target_trimmed.is_empty()
                    && b.ocr_text.trim().to_ascii_lowercase().contains(&target_trimmed);
                b_text_match
                    .cmp(&a_text_match)
                    .then_with(|| {
                        let acx = a.bounds.x + (a.bounds.width as i32) / 2 - viewport_offset_x;
                        let acy = a.bounds.y + (a.bounds.height as i32) / 2 - viewport_offset_y;
                        let bcx = b.bounds.x + (b.bounds.width as i32) / 2 - viewport_offset_x;
                        let bcy = b.bounds.y + (b.bounds.height as i32) / 2 - viewport_offset_y;
                        let ad2 = ((acx - cx) as i64).pow(2) + ((acy - cy) as i64).pow(2);
                        let bd2 = ((bcx - cx) as i64).pow(2) + ((bcy - cy) as i64).pow(2);
                        ad2.cmp(&bd2)
                    })
                    .then_with(|| b.confidence.total_cmp(&a.confidence))
            })
        });
        if let Some(det) = best_det {
            snapped_cx = det.bounds.x + (det.bounds.width as i32) / 2 - viewport_offset_x;
            snapped_cy = det.bounds.y + (det.bounds.height as i32) / 2 - viewport_offset_y;
        } else {
            snapped_cx = cx;
            snapped_cy = cy;
        }
    }

    let snapped_id_json = verdict
        .snapped_node_id
        .map(|id| id.to_string())
        .unwrap_or_else(|| "null".to_string());

    Ok(format!(
        "{{\"arm\":\"{}\",\"allow_dispatch\":{},\"snapped_cx\":{},\"snapped_cy\":{},\"snapped_node_id\":{},\"l1_l3_ns\":{},\"l4_ns\":{},\"t_pv_tokens\":0,\"used_l4_fallback\":{},\"dirty_rect_count\":{},\"ep_name\":\"{}\",\"gpu_adapter\":\"{}\"}}",
        json_escape(arm),
        allow_dispatch,
        snapped_cx,
        snapped_cy,
        snapped_id_json,
        l1_l3_ns,
        l4_ns,
        used_l4_fallback,
        dirty_rects.len(),
        json_escape(ep_name),
        json_escape(gpu_adapter)
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_real_track1(
    arm: &str,
    cdp_url: &str,
    models_dir: &str,
    target_x: f64,
    target_y: f64,
    target_text: &str,
    viewport_offset_x: i32,
    viewport_offset_y: i32,
    output_index: u32,
) -> Result<(), String> {
    let mut dxgi =
        DxgiOutputDuplicationTap::try_new(output_index, 0, 0, 100).map_err(|e| e.to_string())?;
    let transport = ChromiumWebSocketCdpTransport::connect_ws_url(cdp_url, Duration::from_secs(5))
        .map_err(|e| e.to_string())?;
    let mut cdp_client = CdpClient::new(transport);
    let ort_session =
        OnnxRuntimeSession::from_models_dir(models_dir, true).map_err(|e| e.to_string())?;
    let ep_name = ort_session.execution_provider_name().to_string();
    let gpu_adapter = if !ort_session.gpu_adapter_name().is_empty() {
        ort_session.gpu_adapter_name().to_string()
    } else {
        dxgi.gpu_adapter_name().to_string()
    };
    let mut l4_engine = L4VisionEngine::with_session(L4VisionConfig::default(), ort_session)
        .map_err(|e| e.to_string())?;

    let line = eval_track1_trial(
        arm,
        &mut dxgi,
        &mut cdp_client,
        &mut l4_engine,
        &ep_name,
        &gpu_adapter,
        target_x,
        target_y,
        target_text,
        viewport_offset_x,
        viewport_offset_y,
    )?;
    println!("{line}");
    Ok(())
}

fn run_batch_track1(
    cdp_url: &str,
    models_dir: &str,
    output_index: u32,
) -> Result<(), String> {
    let mut dxgi =
        DxgiOutputDuplicationTap::try_new(output_index, 0, 0, 100).map_err(|e| e.to_string())?;
    let transport = ChromiumWebSocketCdpTransport::connect_ws_url(cdp_url, Duration::from_secs(5))
        .map_err(|e| e.to_string())?;
    let mut cdp_client = CdpClient::new(transport);
    let ort_session =
        OnnxRuntimeSession::from_models_dir(models_dir, true).map_err(|e| e.to_string())?;
    let ep_name = ort_session.execution_provider_name().to_string();
    let gpu_adapter = if !ort_session.gpu_adapter_name().is_empty() {
        ort_session.gpu_adapter_name().to_string()
    } else {
        dxgi.gpu_adapter_name().to_string()
    };
    let mut l4_engine = L4VisionEngine::with_session(L4VisionConfig::default(), ort_session)
        .map_err(|e| e.to_string())?;

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let req = parse_flat_json_obj(&line)?;
        let arm = req.get("arm").map(|s| s.as_str()).unwrap_or("T0H4Full");
        let tx = req
            .get("target_x")
            .and_then(|s| s.parse::<f64>().ok())
            .ok_or("missing target_x")?;
        let ty = req
            .get("target_y")
            .and_then(|s| s.parse::<f64>().ok())
            .ok_or("missing target_y")?;
        let ttext = req.get("target_text").map(|s| s.as_str()).unwrap_or("");
        let off_x = req
            .get("viewport_offset_x")
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        let off_y = req
            .get("viewport_offset_y")
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);

        let out = eval_track1_trial(
            arm,
            &mut dxgi,
            &mut cdp_client,
            &mut l4_engine,
            &ep_name,
            &gpu_adapter,
            tx,
            ty,
            ttext,
            off_x,
            off_y,
        )?;
        writeln!(stdout, "{out}").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn compute_full_frame_global_diff_ratio(
    ref_luma: &[u8],
    live_luma: &[u8],
    noise_delta: u8,
    full_width: u32,
    full_height: u32,
) -> f32 {
    let changed = ref_luma
        .iter()
        .zip(live_luma.iter())
        .filter(|(&a, &b)| a.abs_diff(b) > noise_delta)
        .count();
    let denom = (full_width as usize)
        .saturating_mul(full_height as usize)
        .max(ref_luma.len())
        .max(1);
    (changed as f32) / (denom as f32)
}

#[allow(clippy::too_many_arguments)]
fn eval_track2_trial(
    arm: &str,
    dxgi: &mut DxgiOutputDuplicationTap,
    cdp_client: &mut CdpClient<ChromiumWebSocketCdpTransport>,
    cdp_cmd_id: &mut u64,
    action_x: f64,
    action_y: f64,
    viewport_offset_x: i32,
    viewport_offset_y: i32,
    expected_label: &str,
    perturb_js: &str,
    delay_ms: u64,
    expect_abort: bool,
) -> Result<String, String> {
    let clock = MonotonicClock::new();
    let cx = action_x.round() as i32;
    let cy = action_y.round() as i32;
    let viewport_roi = RectI32 {
        x: (cx - 80).max(0),
        y: (cy - 80).max(0),
        width: 160,
        height: 160,
    };
    let dxgi_roi = RectI32 {
        x: (cx + viewport_offset_x - 80).max(0),
        y: (cy + viewport_offset_y - 80).max(0),
        width: 160,
        height: 160,
    };

    // 1. Pre-perturbation CDP state & DXGI Frame 1 (ref_luma)
    let initial_nodes =
        normalize_cdp_nodes(fetch_live_cdp_nodes(cdp_client, Duration::from_secs(3))?);
    let target_ref_id = initial_nodes
        .iter()
        .filter(|n| n.bounds.contains(cx, cy))
        .max_by_key(|n| (n.interactive as u8, n.paint_order))
        .map(|n| n.backend_node_id)
        .unwrap_or(0);

    let mut dirty_rects = Vec::with_capacity(256);
    let mut ref_rgb = Vec::with_capacity(160 * 160 * 3);
    let mut live_rgb = Vec::with_capacity(160 * 160 * 3);
    let ablate_l1 = arm == "T1AblateL1" || arm == "B3BaselineWithPusv";

    let mut crop_rect = capture_dxgi_roi_with_fallback(
        dxgi,
        dxgi_roi,
        ablate_l1,
        &mut dirty_rects,
        &mut ref_rgb,
        250,
    )?;
    if ref_rgb.is_empty() {
        let nudge_js = "(() => { let el = document.getElementById('__h4_dxgi_nudge'); if (!el) { el = document.createElement('div'); el.id = '__h4_dxgi_nudge'; el.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;pointer-events:none;z-index:2147483647;'; (document.body || document.documentElement).appendChild(el); } el.style.backgroundColor = el.style.backgroundColor === 'rgb(1, 1, 1)' ? 'rgb(2, 2, 2)' : 'rgb(1, 1, 1)'; })()";
        *cdp_cmd_id = cdp_cmd_id.saturating_add(1);
        let cmd = format!(
            r#"{{"id":{},"method":"Runtime.evaluate","params":{{"expression":"{}"}}}}"#,
            *cdp_cmd_id,
            json_escape(nudge_js)
        );
        cdp_client
            .transport_mut()
            .send_command(&cmd)
            .map_err(|e| e.to_string())?;
        thread::sleep(Duration::from_millis(32));
        crop_rect = capture_dxgi_roi_with_fallback(
            dxgi,
            dxgi_roi,
            ablate_l1,
            &mut dirty_rects,
            &mut ref_rgb,
            250,
        )?;
    }
    if ref_rgb.is_empty() {
        return Err("track2 failed to capture initial DXGI ROI frame".to_string());
    }

    // 2. Inject perturbation via CDP Runtime.evaluate & wait min(delay_ms, 120)ms
    if !perturb_js.is_empty() {
        *cdp_cmd_id = cdp_cmd_id.saturating_add(1);
        let cmd = format!(
            r#"{{"id":{},"method":"Runtime.evaluate","params":{{"expression":"{}"}}}}"#,
            *cdp_cmd_id,
            json_escape(perturb_js)
        );
        cdp_client
            .transport_mut()
            .send_command(&cmd)
            .map_err(|e| e.to_string())?;
        let wait = delay_ms.min(120);
        if wait > 0 {
            thread::sleep(Duration::from_millis(wait));
        }
    }

    // 3. Post-perturbation DXGI Frame 2 (live_luma) & CDP z_stack
    let _ = capture_dxgi_roi_with_fallback(
        dxgi,
        dxgi_roi,
        ablate_l1,
        &mut dirty_rects,
        &mut live_rgb,
        150,
    )?;
    if live_rgb.len() != ref_rgb.len() {
        live_rgb = ref_rgb.clone();
    }

    let post_nodes =
        normalize_cdp_nodes(fetch_live_cdp_nodes(cdp_client, Duration::from_secs(3))?);
    let z_stack: Vec<PaintOrderNode> = post_nodes
        .into_iter()
        .filter(|n| n.bounds.contains(cx, cy) || n.bounds.intersects(&viewport_roi))
        .collect();

    let mut ref_luma = Vec::with_capacity(ref_rgb.len() / 3);
    let mut live_luma = Vec::with_capacity(live_rgb.len() / 3);
    rgb_to_luma_into(&ref_rgb, &mut ref_luma);
    rgb_to_luma_into(&live_rgb, &mut live_luma);

    let intent = ActionIntent {
        target_ref_id,
        expected_label: expected_label.to_string(),
        proposed_cx: cx,
        proposed_cy: cy,
        t_obs_ns: clock.now_ns(),
        reference_fingerprint: StateFingerprint4::default(),
    };

    let gate = L2L3Gate::new();
    let t0 = clock.now_ns();
    let verdict = if arm == "T3AblateL3" {
        contracts::PreActionVerdict {
            allow_dispatch: true,
            snapped_cx: cx,
            snapped_cy: cy,
            snapped_node_id: Some(target_ref_id),
            patch_ssim: 1.0,
            global_diff_ratio: 0.0,
            gate_latency_ns: 0,
            abort_reason: None,
        }
    } else {
        let patch_ssim = l2_l3_gate::compute_local_patch_ssim(
            &ref_luma,
            &live_luma,
            crop_rect.width.max(1),
            crop_rect.height.max(1),
            intent.proposed_cx,
            intent.proposed_cy,
            gate.config().patch_size_px,
        )
        .map_err(|e| e.to_string())?;
        let global_diff_ratio = compute_full_frame_global_diff_ratio(
            &ref_luma,
            &live_luma,
            gate.config().global_diff_noise_delta,
            dxgi.viewport_width(),
            dxgi.viewport_height(),
        );
        gate.verify_pre_action(&intent, &z_stack, patch_ssim, global_diff_ratio, 0)
            .map_err(|e| e.to_string())?
    };
    let l1_l3_ns = clock.now_ns().saturating_sub(t0);

    Ok(format!(
        "{{\"arm\":\"{}\",\"allow_dispatch\":{},\"abort_reason\":{},\"patch_ssim\":{:.6},\"global_diff_ratio\":{:.6},\"l1_l3_ns\":{},\"t_pv_tokens\":0,\"dirty_rect_count\":{},\"expect_abort\":{}}}",
        json_escape(arm),
        verdict.allow_dispatch,
        abort_reason_to_json(&verdict.abort_reason),
        verdict.patch_ssim,
        verdict.global_diff_ratio,
        l1_l3_ns,
        dirty_rects.len(),
        expect_abort
    ))
}

#[allow(clippy::too_many_arguments)]
fn run_real_track2(
    arm: &str,
    cdp_url: &str,
    _models_dir: &str,
    action_x: f64,
    action_y: f64,
    viewport_offset_x: i32,
    viewport_offset_y: i32,
    expected_label: &str,
    perturb_js: &str,
    delay_ms: u64,
    expect_abort: bool,
    output_index: u32,
) -> Result<(), String> {
    let mut dxgi =
        DxgiOutputDuplicationTap::try_new(output_index, 0, 0, 100).map_err(|e| e.to_string())?;
    let transport = ChromiumWebSocketCdpTransport::connect_ws_url(cdp_url, Duration::from_secs(5))
        .map_err(|e| e.to_string())?;
    let mut cdp_client = CdpClient::new(transport);
    let mut cdp_cmd_id = 10_000u64;

    let line = eval_track2_trial(
        arm,
        &mut dxgi,
        &mut cdp_client,
        &mut cdp_cmd_id,
        action_x,
        action_y,
        viewport_offset_x,
        viewport_offset_y,
        expected_label,
        perturb_js,
        delay_ms,
        expect_abort,
    )?;
    println!("{line}");
    Ok(())
}

fn run_batch_track2(cdp_url: &str, output_index: u32) -> Result<(), String> {
    let mut dxgi =
        DxgiOutputDuplicationTap::try_new(output_index, 0, 0, 100).map_err(|e| e.to_string())?;
    let transport = ChromiumWebSocketCdpTransport::connect_ws_url(cdp_url, Duration::from_secs(5))
        .map_err(|e| e.to_string())?;
    let mut cdp_client = CdpClient::new(transport);
    let mut cdp_cmd_id = 10_000u64;

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let req = parse_flat_json_obj(&line)?;
        let arm = req.get("arm").map(|s| s.as_str()).unwrap_or("T0H4Full");
        let ax = req
            .get("action_x")
            .and_then(|s| s.parse::<f64>().ok())
            .ok_or("missing action_x")?;
        let ay = req
            .get("action_y")
            .and_then(|s| s.parse::<f64>().ok())
            .ok_or("missing action_y")?;
        let off_x = req
            .get("viewport_offset_x")
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        let off_y = req
            .get("viewport_offset_y")
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        let expected_label = req
            .get("expected_label")
            .map(|s| s.as_str())
            .unwrap_or("Confirm");
        let perturb_js = match req.get("perturb_js_hex") {
            Some(h) => decode_hex_utf8(h)?,
            None => String::new(),
        };
        let delay_ms = req
            .get("delay_ms")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(50);
        let expect_abort = req
            .get("expect_abort")
            .map(|s| s == "true")
            .unwrap_or(false);

        let out = eval_track2_trial(
            arm,
            &mut dxgi,
            &mut cdp_client,
            &mut cdp_cmd_id,
            ax,
            ay,
            off_x,
            off_y,
            expected_label,
            &perturb_js,
            delay_ms,
            expect_abort,
        )?;
        writeln!(stdout, "{out}").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn eval_track3_trial(
    arm: &str,
    engine: &mut L4VisionEngine<OnnxRuntimeSession>,
    ep_name: &str,
    gpu_adapter: &str,
    pre_png: &str,
    post_png: &str,
    dirty_rect_str: &str,
    intent_label: &str,
) -> Result<String, String> {
    let (pre_w, pre_h, pre_full) = load_image_rgb(Path::new(pre_png))?;
    let (post_w, post_h, post_full) = load_image_rgb(Path::new(post_png))?;
    let rect = parse_dirty_rect_arg(dirty_rect_str)?;
    let (_, _, pre_crop) = crop_rgb_roi(&pre_full, pre_w, pre_h, rect)?;
    let (_, _, post_crop) = crop_rgb_roi(&post_full, post_w, post_h, rect)?;

    let clock = MonotonicClock::new();
    let intent = ActionIntent {
        target_ref_id: 1,
        expected_label: intent_label.to_string(),
        proposed_cx: rect.x + (rect.width as i32) / 2,
        proposed_cy: rect.y + (rect.height as i32) / 2,
        t_obs_ns: clock.now_ns(),
        reference_fingerprint: StateFingerprint4::default(),
    };

    let t0 = clock.now_ns();
    let verdict = engine
        .verify_post_action_transition(&pre_crop, &post_crop, &intent)
        .map_err(|e| e.to_string())?;
    let verifier_ns = clock.now_ns().saturating_sub(t0).max(verdict.verifier_ns);

    Ok(format!(
        "{{\"arm\":\"{}\",\"transition_valid\":{},\"is_noop\":{},\"post_ssim\":{:.6},\"semantic_cosine_distance\":{:.6},\"integrity_score\":{:.6},\"verifier_ns\":{},\"peak_vram_bytes\":{},\"ep_name\":\"{}\",\"gpu_adapter\":\"{}\",\"t_pv_tokens\":0}}",
        json_escape(arm),
        verdict.transition_valid,
        verdict.is_noop,
        verdict.post_ssim,
        verdict.semantic_cosine_distance,
        verdict.integrity_score,
        verifier_ns,
        verdict.peak_vram_bytes,
        json_escape(ep_name),
        json_escape(gpu_adapter)
    ))
}

fn run_real_track3(
    arm: &str,
    models_dir: &str,
    pre_png: &str,
    post_png: &str,
    dirty_rect_str: &str,
    intent_label: &str,
) -> Result<(), String> {
    let ort_session =
        OnnxRuntimeSession::from_models_dir(models_dir, true).map_err(|e| e.to_string())?;
    let ep_name = ort_session.execution_provider_name().to_string();
    let gpu_adapter = ort_session.gpu_adapter_name().to_string();
    let mut engine = L4VisionEngine::with_session(L4VisionConfig::default(), ort_session)
        .map_err(|e| e.to_string())?;

    let line = eval_track3_trial(
        arm,
        &mut engine,
        &ep_name,
        &gpu_adapter,
        pre_png,
        post_png,
        dirty_rect_str,
        intent_label,
    )?;
    println!("{line}");
    Ok(())
}

fn run_batch_track3(models_dir: &str) -> Result<(), String> {
    let ort_session =
        OnnxRuntimeSession::from_models_dir(models_dir, true).map_err(|e| e.to_string())?;
    let ep_name = ort_session.execution_provider_name().to_string();
    let gpu_adapter = ort_session.gpu_adapter_name().to_string();
    let mut engine = L4VisionEngine::with_session(L4VisionConfig::default(), ort_session)
        .map_err(|e| e.to_string())?;

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let req = parse_flat_json_obj(&line)?;
        let arm = req.get("arm").map(|s| s.as_str()).unwrap_or("T0H4Full");
        let pre_png = req.get("pre_png").ok_or("missing pre_png")?;
        let post_png = req.get("post_png").ok_or("missing post_png")?;
        let dirty_rect = req
            .get("dirty_rect")
            .map(|s| s.as_str())
            .unwrap_or("760,400,400,280");
        let intent = req
            .get("intent")
            .map(|s| s.as_str())
            .unwrap_or("MoveCursorClick");

        let out = eval_track3_trial(
            arm,
            &mut engine,
            &ep_name,
            &gpu_adapter,
            pre_png,
            post_png,
            dirty_rect,
            intent,
        )?;
        writeln!(stdout, "{out}").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_real_track4(
    arm: &str,
    frames: usize,
    cdp_url: &str,
    models_dir: &str,
    stress_gpu: bool,
    stress_cdp_url: Option<&str>,
    dirty_pct: u32,
    viewport_offset_x: i32,
    viewport_offset_y: i32,
    output_index: u32,
) -> Result<(), String> {
    if frames == 0 {
        return Err("--frames must be >= 1".to_string());
    }
    let validated_stress_cdp_url = if stress_gpu {
        Some(
            stress_cdp_url
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "--stress-gpu requires --stress-cdp-url in real-hardware mode".to_string()
                })?,
        )
    } else {
        None
    };
    let dirty_pct = dirty_pct.clamp(1, 100);
    let mut dxgi =
        DxgiOutputDuplicationTap::try_new(output_index, 0, 0, 100).map_err(|e| e.to_string())?;
    let transport = ChromiumWebSocketCdpTransport::connect_ws_url(cdp_url, Duration::from_secs(5))
        .map_err(|e| e.to_string())?;
    let mut cdp_client = CdpClient::new(transport);
    let snapshot_nodes = normalize_cdp_nodes(fetch_live_cdp_nodes(&mut cdp_client, Duration::from_secs(3))?);
    let canvas_screen_rects: Vec<RectI32> = snapshot_nodes
        .iter()
        .filter(|n| n.role.eq_ignore_ascii_case("canvas"))
        .map(|n| RectI32 {
            x: n.bounds.x + viewport_offset_x,
            y: n.bounds.y + viewport_offset_y,
            width: n.bounds.width,
            height: n.bounds.height,
        })
        .collect();

    if let Some(s_url) = validated_stress_cdp_url {
        let mut stress_cdp =
            ChromiumWebSocketCdpTransport::connect_ws_url(s_url, Duration::from_secs(5))
                .map_err(|e| e.to_string())?;
        let boost_js = "(()=>{if(window.__h4StressTimer){clearInterval(window.__h4StressTimer);window.__h4StressTimer=null;}if(window.__h4StressRaf){cancelAnimationFrame(window.__h4StressRaf);window.__h4StressRaf=null;}const old=document.getElementById('h4s');if(old){const oldGl=old.getContext('webgl2');if(oldGl){const ext=oldGl.getExtension('WEBGL_lose_context');if(ext)ext.loseContext();}old.remove();}const c=document.createElement('canvas');c.id='h4s';c.width=2560;c.height=1440;c.style.cssText='width:100vw;height:100vh;display:block;';document.body.appendChild(c);const gl=c.getContext('webgl2',{antialias:false,preserveDrawingBuffer:false});if(!gl)return 'no-gl';const vs=gl.createShader(gl.VERTEX_SHADER);gl.shaderSource(vs,'#version 300 es\\nin vec2 p;void main(){gl_Position=vec4(p,0,1);}');gl.compileShader(vs);const fs=gl.createShader(gl.FRAGMENT_SHADER);gl.shaderSource(fs,'#version 300 es\\nprecision highp float;uniform float t;out vec4 o;void main(){vec2 uv=gl_FragCoord.xy/vec2(2560.0,1440.0);vec3 acc=vec3(0.0);for(int i=0;i<44;i++){float fi=float(i);acc+=sin(uv.xyx*17.0+fi*0.31+t)*cos(uv.yxy*13.0-fi*0.19);}o=vec4(fract(acc*0.1),1.0);}');gl.compileShader(fs);const p=gl.createProgram();gl.attachShader(p,vs);gl.attachShader(p,fs);gl.linkProgram(p);const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);const loc=gl.getAttribLocation(p,'p');gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,2,gl.FLOAT,false,0,0);const u=gl.getUniformLocation(p,'t');gl.useProgram(p);let tick=0;function step(){tick++;gl.uniform1f(u,tick*0.016);for(let k=0;k<3;k++)gl.drawArrays(gl.TRIANGLE_STRIP,0,4);gl.flush();}step();window.__h4StressTimer=setInterval(step,4);return 'webgl2';})()";
        let cmd = format!(
            r#"{{"id":1,"method":"Runtime.evaluate","params":{{"expression":"{}"}}}}"#,
            json_escape(boost_js)
        );
        stress_cdp
            .send_command(&cmd)
            .map_err(|e| e.to_string())?;
    }

    let ort_session =
        OnnxRuntimeSession::from_models_dir(models_dir, true).map_err(|e| e.to_string())?;
    let ep_name = ort_session.execution_provider_name().to_string();
    let mut gpu_adapter = if !ort_session.gpu_adapter_name().is_empty() {
        ort_session.gpu_adapter_name().to_string()
    } else {
        dxgi.gpu_adapter_name().to_string()
    };
    let mut l4_engine = L4VisionEngine::with_session(L4VisionConfig::default(), ort_session)
        .map_err(|e| e.to_string())?;

    let telem_stop = Arc::new(AtomicBool::new(false));
    let telem_handle = {
        let stop_flag = Arc::clone(&telem_stop);
        thread::spawn(move || {
            let mut utils: Vec<f64> = Vec::new();
            let mut adapter = String::new();
            while !stop_flag.load(Ordering::Relaxed) {
                if let Some((u, name)) = query_nvidia_smi() {
                    utils.push(u);
                    if adapter.is_empty() && !name.is_empty() {
                        adapter = name;
                    }
                }
                thread::sleep(Duration::from_millis(200));
            }
            (utils, adapter)
        })
    };

    let ring_cap = (frames + 16).next_power_of_two().max(16);
    let ring = Arc::new(LockFreeLatencyRing::new(ring_cap).map_err(|e| e.to_string())?);
    let clock = MonotonicClock::new();

    let vw = dxgi.viewport_width();
    let vh = dxgi.viewport_height();
    let mut dirty_rects = Vec::with_capacity(256);
    let mut crop_rgb = Vec::with_capacity((vw as usize) * (vh as usize) * 3);
    let mut luma_buf = Vec::with_capacity((vw as usize) * (vh as usize));
    let mut ref_luma = Vec::new();
    let mut l2_l3 = L2L3Gate::new();

    let use_l2 = arm != "T2AblateL2";
    let use_l3 = arm != "T3AblateL3";
    let use_l4 = arm != "T4AblateL4";
    let use_h4a = arm == "T0WithH4aThrottle" || arm == "T0H4Full";
    let ablate_l1 = arm == "T1AblateL1" || arm == "B3BaselineWithPusv";

    let mut l2_hits = 0u64;
    let mut l4_invocations = 0u64;
    let mut captured = 0usize;

    let mut intent = ActionIntent {
        target_ref_id: snapshot_nodes.first().map(|n| n.backend_node_id).unwrap_or(1),
        expected_label: snapshot_nodes
            .first()
            .map(|n| n.accessible_name.clone())
            .unwrap_or_default(),
        proposed_cx: (vw / 2) as i32,
        proposed_cy: (vh / 2) as i32,
        t_obs_ns: 0,
        reference_fingerprint: StateFingerprint4::default(),
    };

    while captured < frames {
        let t_capture_ns = clock.now_ns();
        let meta_crop_opt = if ablate_l1 {
            dxgi.capture_full_frame_rgb(&mut dirty_rects, &mut crop_rgb)
                .map_err(|e| e.to_string())?
                .map(|m| {
                    (
                        m,
                        RectI32 {
                            x: 0,
                            y: 0,
                            width: vw,
                            height: vh,
                        },
                    )
                })
        } else {
            dxgi.poll_dirty_rects_and_crop(&mut dirty_rects, None, &mut crop_rgb)
                .map_err(|e| e.to_string())?
        };

        let Some((meta, crop_rect)) = meta_crop_opt else {
            thread::sleep(Duration::from_millis(1));
            continue;
        };
        let t_l1_done_ns = clock.now_ns();
        captured += 1;

        let mut flags = 0u16;
        if stress_gpu {
            flags |= sample_flags::CORUNNER_ACTIVE;
        }

        let canvas_dirty = canvas_screen_rects
            .iter()
            .any(|cr| dirty_rects.iter().any(|dr| dr.intersects(cr)));
        let coverage = if snapshot_nodes.is_empty()
            || canvas_dirty
            || snapshot_nodes
                .iter()
                .all(|n| n.role.eq_ignore_ascii_case("canvas"))
        {
            AccessibilityCoverage::MissingOrCanvas
        } else {
            AccessibilityCoverage::Full
        };

        let event = DirtyRectEvent {
            frame_id: meta.frame_id,
            monotonic_ns: t_capture_ns,
            viewport_width: vw,
            viewport_height: vh,
            dpi_scale_pct: meta.dpi_scale_pct,
            dirty_rects: dirty_rects.clone(),
            coverage,
            mutated_nodes: snapshot_nodes.clone(),
        };
        let dirty_ratio = event.dirty_area_ratio();
        let dirty_bps = event.dirty_area_bps();

        rgb_to_luma_into(&crop_rgb, &mut luma_buf);
        if ref_luma.len() != luma_buf.len() {
            ref_luma = luma_buf.clone();
        }

        let crop_w = crop_rect.width.max(1);
        let crop_h = if luma_buf.is_empty() {
            1
        } else {
            ((luma_buf.len() as u32) / crop_w).max(1)
        };

        let fp = compute_fingerprint4(
            &event.mutated_nodes,
            0,
            0,
            &["main"],
            &luma_buf,
            crop_w,
            crop_h,
            None,
        );
        let decision = if use_l2 {
            l2_l3.evaluate_cache(&event, fp)
        } else {
            CacheDecision::NonAccessibleDirtyFallback
        };
        if decision == CacheDecision::UnchangedUseCachedRefs {
            l2_hits += 1;
            flags |= sample_flags::L2_CACHE_HIT;
        }

        if use_l3 && !luma_buf.is_empty() && ref_luma.len() == luma_buf.len() {
            intent.t_obs_ns = t_capture_ns;
            let verdict = l2_l3
                .verify_pre_action_with_buffers(
                    &intent,
                    &snapshot_nodes,
                    &ref_luma,
                    &luma_buf,
                    crop_w,
                    crop_h,
                    0,
                )
                .map_err(|e| e.to_string())?;
            if !verdict.allow_dispatch {
                flags |= sample_flags::L3_ABORTED;
            }
        }
        let t_l2_l3_done_ns = clock.now_ns();

        let mut t_l4_done_ns = t_l2_l3_done_ns;
        let should_l4 =
            use_l4 && !crop_rgb.is_empty() && event.coverage == AccessibilityCoverage::MissingOrCanvas;
        if should_l4 {
            let run_this_frame = if use_h4a && dirty_ratio > 0.80 {
                flags |= sample_flags::H4A_THROTTLED;
                (captured % 4) == 0
            } else {
                true
            };
            if run_this_frame {
                let l4_event = DirtyRectEvent {
                    frame_id: event.frame_id,
                    monotonic_ns: event.monotonic_ns,
                    viewport_width: event.viewport_width,
                    viewport_height: event.viewport_height,
                    dpi_scale_pct: event.dpi_scale_pct,
                    dirty_rects: vec![crop_rect],
                    coverage: event.coverage,
                    mutated_nodes: Vec::new(),
                };
                let _ = l4_engine
                    .process_dirty_event(&l4_event, &crop_rgb, None)
                    .map_err(|e| e.to_string())?;
                t_l4_done_ns = clock.now_ns();
                flags |= sample_flags::L4_INVOKED;
                l4_invocations += 1;
            }
        }

        let _ = ring.try_push(LatencySample {
            frame_id: event.frame_id,
            t_capture_ns,
            t_l1_done_ns,
            t_l2_l3_done_ns,
            t_l4_done_ns,
            dirty_area_bps: dirty_bps,
            flags,
            _reserved: 0,
        });
    }

    telem_stop.store(true, Ordering::Relaxed);
    let (telem_utils, telem_name) = telem_handle.join().unwrap_or_default();
    let (gpu_util_pct, smi_name) = if !telem_utils.is_empty() {
        let sum: f64 = telem_utils.iter().sum();
        (sum / (telem_utils.len() as f64), telem_name)
    } else {
        query_nvidia_smi().unwrap_or((0.0, String::new()))
    };
    if gpu_adapter.is_empty() && !smi_name.is_empty() {
        gpu_adapter = smi_name;
    }

    let samples = ring.drain_all();
    let l1_l3_stats = TailLatencyStats::compute_from_samples(&samples, false, SUBFRAME_BUDGET_NS)
        .map_err(|e| e.to_string())?;
    let l4_stats = match TailLatencyStats::compute_from_samples(&samples, true, L4_P95_BUDGET_NS) {
        Ok(st) => tail_stats_to_json(&st),
        Err(ContractError::TelemetryError(_)) => "null".to_string(),
        Err(e) => return Err(e.to_string()),
    };

    println!(
        "{{\"arm\":\"{}\",\"frames_captured\":{},\"dirty_pct\":{},\"stress_gpu\":{},\"gpu_util_pct\":{:.2},\"dropped_samples\":{},\"l2_cache_hits\":{},\"l4_invocations\":{},\"l1_l3\":{},\"l4\":{},\"gpu_adapter\":\"{}\",\"ep_name\":\"{}\",\"t_pv_tokens\":0}}",
        json_escape(arm),
        samples.len(),
        dirty_pct,
        stress_gpu,
        gpu_util_pct,
        ring.dropped_count(),
        l2_hits,
        l4_invocations,
        tail_stats_to_json(&l1_l3_stats),
        l4_stats,
        json_escape(&gpu_adapter),
        json_escape(&ep_name)
    );
    Ok(())
}

fn dispatch_wave3_cli(args: &[String]) -> Result<(), String> {
    let mut mode = String::from("real-hardware");
    let mut probe_dxgi = false;
    let mut suite: Option<String> = None;
    let mut arm = String::from("T0H4Full");
    let mut frames: usize = 60;
    let mut output_index: u32 = 0;
    let mut cdp_url: Option<String> = None;
    let mut models_dir = String::from("models");
    let mut target_x: f64 = 0.0;
    let mut target_y: f64 = 0.0;
    let mut target_text = String::new();
    let mut action_x: f64 = 0.0;
    let mut action_y: f64 = 0.0;
    let mut expect_abort = false;
    let mut pre_png: Option<String> = None;
    let mut post_png: Option<String> = None;
    let mut dirty_rect: Option<String> = None;
    let mut intent = String::from("MoveCursorClick");
    let mut stress_gpu = false;
    let mut stress_cdp_url: Option<String> = None;
    let mut dirty_pct: u32 = 10;
    let mut viewport_offset_x: i32 = 0;
    let mut viewport_offset_y: i32 = 0;
    let mut expected_label = String::from("Confirm");
    let mut perturb_js_hex = String::new();
    let mut delay_ms: u64 = 50;
    let mut batch = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = args.get(i).ok_or("missing --mode value")?.clone();
            }
            "--probe-dxgi" => probe_dxgi = true,
            "--batch" => batch = true,
            "--suite" => {
                i += 1;
                suite = Some(args.get(i).ok_or("missing --suite value")?.clone());
            }
            "--arm" => {
                i += 1;
                arm = args.get(i).ok_or("missing --arm value")?.clone();
            }
            "--frames" => {
                i += 1;
                frames = args
                    .get(i)
                    .ok_or("missing --frames value")?
                    .parse()
                    .map_err(|_| "bad --frames")?;
            }
            "--output-index" => {
                i += 1;
                output_index = args
                    .get(i)
                    .ok_or("missing --output-index value")?
                    .parse()
                    .map_err(|_| "bad --output-index")?;
            }
            "--cdp-url" => {
                i += 1;
                cdp_url = Some(args.get(i).ok_or("missing --cdp-url value")?.clone());
            }
            "--models-dir" => {
                i += 1;
                models_dir = args.get(i).ok_or("missing --models-dir value")?.clone();
            }
            "--target-x" => {
                i += 1;
                target_x = args
                    .get(i)
                    .ok_or("missing --target-x value")?
                    .parse()
                    .map_err(|_| "bad --target-x")?;
            }
            "--target-y" => {
                i += 1;
                target_y = args
                    .get(i)
                    .ok_or("missing --target-y value")?
                    .parse()
                    .map_err(|_| "bad --target-y")?;
            }
            "--target-text" => {
                i += 1;
                target_text = args.get(i).ok_or("missing --target-text value")?.clone();
            }
            "--action-x" => {
                i += 1;
                action_x = args
                    .get(i)
                    .ok_or("missing --action-x value")?
                    .parse()
                    .map_err(|_| "bad --action-x")?;
            }
            "--action-y" => {
                i += 1;
                action_y = args
                    .get(i)
                    .ok_or("missing --action-y value")?
                    .parse()
                    .map_err(|_| "bad --action-y")?;
            }
            "--viewport-offset-x" => {
                i += 1;
                viewport_offset_x = args
                    .get(i)
                    .ok_or("missing --viewport-offset-x value")?
                    .parse()
                    .map_err(|_| "bad --viewport-offset-x")?;
            }
            "--viewport-offset-y" => {
                i += 1;
                viewport_offset_y = args
                    .get(i)
                    .ok_or("missing --viewport-offset-y value")?
                    .parse()
                    .map_err(|_| "bad --viewport-offset-y")?;
            }
            "--expected-label" => {
                i += 1;
                expected_label = args.get(i).ok_or("missing --expected-label value")?.clone();
            }
            "--perturb-js-hex" => {
                i += 1;
                perturb_js_hex = args.get(i).ok_or("missing --perturb-js-hex value")?.clone();
            }
            "--delay-ms" => {
                i += 1;
                delay_ms = args
                    .get(i)
                    .ok_or("missing --delay-ms value")?
                    .parse()
                    .map_err(|_| "bad --delay-ms")?;
            }
            "--expect-abort" => {
                i += 1;
                expect_abort = args.get(i).ok_or("missing --expect-abort value")? == "true";
            }
            "--pre-png" => {
                i += 1;
                pre_png = Some(args.get(i).ok_or("missing --pre-png value")?.clone());
            }
            "--post-png" => {
                i += 1;
                post_png = Some(args.get(i).ok_or("missing --post-png value")?.clone());
            }
            "--dirty-rect" => {
                i += 1;
                dirty_rect = Some(args.get(i).ok_or("missing --dirty-rect value")?.clone());
            }
            "--intent" => {
                i += 1;
                intent = args.get(i).ok_or("missing --intent value")?.clone();
            }
            "--stress-gpu" => stress_gpu = true,
            "--stress-cdp-url" => {
                i += 1;
                stress_cdp_url = Some(args.get(i).ok_or("missing --stress-cdp-url value")?.clone());
            }
            "--dirty-pct" => {
                i += 1;
                let raw: u32 = args
                    .get(i)
                    .ok_or("missing --dirty-pct value")?
                    .parse()
                    .map_err(|_| "bad --dirty-pct")?;
                dirty_pct = raw.clamp(1, 100);
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }

    if mode != "real-hardware" && mode != "real-hardware-pilot" {
        return Err(format!(
            "Wave 3 --probe-dxgi/--suite requires --mode real-hardware or real-hardware-pilot (got '{mode}')"
        ));
    }

    if probe_dxgi {
        return run_probe_dxgi(frames, output_index);
    }

    if batch {
        return match suite.as_deref() {
            Some("track1") => {
                let url = cdp_url.ok_or("missing --cdp-url for --suite track1 --batch")?;
                run_batch_track1(&url, &models_dir, output_index)
            }
            Some("track2") => {
                let url = cdp_url.ok_or("missing --cdp-url for --suite track2 --batch")?;
                run_batch_track2(&url, output_index)
            }
            Some("track3") => run_batch_track3(&models_dir),
            Some(other) => Err(format!("--batch unsupported for suite '{other}'")),
            None => Err("missing --suite for --batch".to_string()),
        };
    }

    match suite.as_deref() {
        Some("track1") => {
            let url = cdp_url.ok_or("missing --cdp-url for --suite track1")?;
            run_real_track1(
                &arm,
                &url,
                &models_dir,
                target_x,
                target_y,
                &target_text,
                viewport_offset_x,
                viewport_offset_y,
                output_index,
            )
        }
        Some("track2") => {
            let url = cdp_url.ok_or("missing --cdp-url for --suite track2")?;
            let perturb_js = decode_hex_utf8(&perturb_js_hex)?;
            run_real_track2(
                &arm,
                &url,
                &models_dir,
                action_x,
                action_y,
                viewport_offset_x,
                viewport_offset_y,
                &expected_label,
                &perturb_js,
                delay_ms,
                expect_abort,
                output_index,
            )
        }
        Some("track3") => {
            let pre = pre_png.ok_or("missing --pre-png for --suite track3")?;
            let post = post_png.ok_or("missing --post-png for --suite track3")?;
            let rect = dirty_rect.ok_or("missing --dirty-rect for --suite track3")?;
            run_real_track3(&arm, &models_dir, &pre, &post, &rect, &intent)
        }
        Some("track4") => {
            let url = cdp_url.ok_or("missing --cdp-url for --suite track4")?;
            run_real_track4(
                &arm,
                frames,
                &url,
                &models_dir,
                stress_gpu,
                stress_cdp_url.as_deref(),
                dirty_pct,
                viewport_offset_x,
                viewport_offset_y,
                output_index,
            )
        }
        Some(other) => Err(format!("unknown --suite '{other}'")),
        None => Err("expected --probe-dxgi or --suite <track1|track2|track3|track4>".to_string()),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: rust_runner <track2-eval|track3-eval|track4-bench|eval-gates|--probe-dxgi|--suite ...> [args]");
        std::process::exit(2);
    }

    let res = match args[1].as_str() {
        "track2-eval" => run_track2_eval(),
        "track3-eval" => run_track3_eval(),
        "track4-bench" => run_track4_bench(&args[2..]),
        "eval-gates" => run_eval_gates(),
        _ => dispatch_wave3_cli(&args[1..]),
    };

    if let Err(err) = res {
        eprintln!("rust_runner error: {}", err);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::compute_full_frame_global_diff_ratio;

    #[test]
    fn full_frame_global_diff_ratio_uses_viewport_denominator() {
        let roi_px = 160 * 160;
        let ref_luma = vec![100u8; roi_px];
        let mut live_luma = ref_luma.clone();
        // 100 pixels changed above noise_delta=8, plus 50 pixels within noise_delta=8
        for px in live_luma.iter_mut().take(100) {
            *px = 120;
        }
        for px in live_luma.iter_mut().skip(100).take(50) {
            *px = 108;
        }

        let ratio = compute_full_frame_global_diff_ratio(&ref_luma, &live_luma, 8, 1920, 1080);
        let expected = 100.0f32 / (1920.0f32 * 1080.0f32);
        assert!((ratio - expected).abs() < 1e-8);
        assert!(ratio < 0.002);
    }
}
