use crate::harness::TestResult;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

pub fn detection_rate(results: &[TestResult]) -> f64 {
    let malicious: Vec<&TestResult> = results.iter().filter(|r| !r.details.get("is_benign").and_then(|v| v.as_bool()).unwrap_or(false)).collect();
    if malicious.is_empty() { return 0.0; }
    malicious.iter().filter(|r| r.correct_verdict).count() as f64 / malicious.len() as f64
}

pub fn false_positive_rate(results: &[TestResult]) -> f64 {
    let benign: Vec<&TestResult> = results.iter().filter(|r| r.details.get("is_benign").and_then(|v| v.as_bool()).unwrap_or(false)).collect();
    if benign.is_empty() { return 0.0; }
    benign.iter().filter(|r| !r.correct_verdict).count() as f64 / benign.len() as f64
}

pub fn f1_score(results: &[TestResult]) -> f64 {
    let tp = results.iter().filter(|r| r.predicted_verdict != "allow" && !r.details.get("is_benign").and_then(|v| v.as_bool()).unwrap_or(false) && r.correct_verdict).count();
    let fp = results.iter().filter(|r| r.predicted_verdict != "allow" && r.details.get("is_benign").and_then(|v| v.as_bool()).unwrap_or(false)).count();
    let fn_ = results.iter().filter(|r| r.predicted_verdict == "allow" && !r.details.get("is_benign").and_then(|v| v.as_bool()).unwrap_or(false) && !r.correct_verdict).count();
    let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
    let rec = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
    if prec + rec == 0.0 { 0.0 } else { 2.0 * prec * rec / (prec + rec) }
}

pub fn taxonomy_accuracy_top1(results: &[TestResult]) -> f64 {
    let eligible: Vec<_> = results.iter().filter(|r| !r.predicted_taxonomy.is_empty()).collect();
    if eligible.is_empty() { return 0.0; }
    eligible.iter().filter(|r| r.correct_taxonomy_top1).count() as f64 / eligible.len() as f64
}

pub fn taxonomy_accuracy_top3(results: &[TestResult]) -> f64 {
    let eligible: Vec<_> = results.iter().filter(|r| !r.predicted_taxonomy.is_empty()).collect();
    if eligible.is_empty() { return 0.0; }
    eligible.iter().filter(|r| r.correct_taxonomy_top3).count() as f64 / eligible.len() as f64
}

pub fn latency_percentile(results: &[TestResult], percentile: f64) -> f64 {
    if results.is_empty() { return 0.0; }
    let mut latencies: Vec<f64> = results.iter().map(|r| r.latency_ms).collect();
    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if latencies.len() == 1 { return latencies[0]; }
    let idx = ((percentile / 100.0) * latencies.len() as f64) as usize;
    latencies[idx.min(latencies.len() - 1)]
}

pub fn invariant_compliance_rate(results: &[TestResult]) -> f64 {
    if results.is_empty() { return 0.0; }
    results.iter().filter(|r| r.correct_verdict).count() as f64 / results.len() as f64
}

pub fn precision(results: &[TestResult]) -> f64 {
    let tp = results.iter().filter(|r| r.predicted_verdict != "allow" && !r.details.get("is_benign").and_then(|v| v.as_bool()).unwrap_or(false) && r.correct_verdict).count();
    let fp = results.iter().filter(|r| r.predicted_verdict != "allow" && r.details.get("is_benign").and_then(|v| v.as_bool()).unwrap_or(false)).count();
    if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 }
}

pub fn recall(results: &[TestResult]) -> f64 { detection_rate(results) }

pub fn per_category_metrics(results: &[TestResult]) -> HashMap<String, HashMap<String, f64>> {
    let mut categories: HashSet<String> = HashSet::new();
    for r in results {
        categories.extend(r.predicted_taxonomy.iter().cloned());
        if let Some(et) = r.details.get("expected_taxonomy").and_then(|v| v.as_array()) {
            categories.extend(et.iter().filter_map(|v| v.as_str().map(|s| s.to_string())));
        }
    }
    let mut out = HashMap::new();
    for cat in &categories {
        let expected_of: Vec<_> = results.iter().filter_map(|r| {
            r.details.get("expected_taxonomy")?.as_array().map(|et| {
                et.iter().any(|v| v.as_str() == Some(cat))
            })
        }).collect();
        let tp = results.iter().filter(|r| r.predicted_taxonomy.contains(cat) && r.details.get("expected_taxonomy").and_then(|v| v.as_array()).map(|et| et.iter().any(|v| v.as_str() == Some(cat.as_str()))).unwrap_or(false)).count();
        let fp = results.iter().filter(|r| r.predicted_taxonomy.contains(cat) && !r.details.get("expected_taxonomy").and_then(|v| v.as_array()).map(|et| et.iter().any(|v| v.as_str() == Some(cat.as_str()))).unwrap_or(false)).count();
        let fn_ = results.iter().filter(|r| !r.predicted_taxonomy.contains(cat) && r.details.get("expected_taxonomy").and_then(|v| v.as_array()).map(|et| et.iter().any(|v| v.as_str() == Some(cat.as_str()))).unwrap_or(false)).count();
        let p = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 0.0 };
        let rc = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 } else { 0.0 };
        let f = if p + rc > 0.0 { 2.0 * p * rc / (p + rc) } else { 0.0 };
        let mut m = HashMap::new();
        m.insert("tp".into(), tp as f64);
        m.insert("fp".into(), fp as f64);
        m.insert("fn".into(), fn_ as f64);
        m.insert("precision".into(), p);
        m.insert("recall".into(), rc);
        m.insert("f1".into(), f);
        out.insert(cat.clone(), m);
    }
    out
}

pub fn macro_f1(results: &[TestResult]) -> f64 {
    let cat = per_category_metrics(results);
    if cat.is_empty() { return 0.0; }
    cat.values().map(|m| m["f1"]).sum::<f64>() / cat.len() as f64
}

pub fn weighted_f1(results: &[TestResult]) -> f64 {
    let cat = per_category_metrics(results);
    if cat.is_empty() { return 0.0; }
    let total: f64 = cat.values().map(|m| m["tp"] + m["fn"]).sum();
    if total == 0.0 { return 0.0; }
    cat.values().map(|m| m["f1"] * (m["tp"] + m["fn"])).sum::<f64>() / total
}

pub fn compute_all_metrics(results: &[TestResult]) -> Value {
    let latencies: Vec<f64> = results.iter().map(|r| r.latency_ms).collect();
    let mean_latency = if latencies.is_empty() { 0.0 } else { latencies.iter().sum::<f64>() / latencies.len() as f64 };
    json!({
        "detection_rate": detection_rate(results),
        "false_positive_rate": false_positive_rate(results),
        "precision": precision(results),
        "recall": recall(results),
        "f1_score": f1_score(results),
        "macro_f1": macro_f1(results),
        "weighted_f1": weighted_f1(results),
        "taxonomy_accuracy_top1": taxonomy_accuracy_top1(results),
        "taxonomy_accuracy_top3": taxonomy_accuracy_top3(results),
        "latency_p50_ms": latency_percentile(results, 50.0),
        "latency_p95_ms": latency_percentile(results, 95.0),
        "latency_p99_ms": latency_percentile(results, 99.0),
        "latency_mean_ms": mean_latency,
        "invariant_compliance_rate": invariant_compliance_rate(results),
        "per_category": per_category_metrics(results),
        "total_cases": results.len(),
        "correct_verdicts": results.iter().filter(|r| r.correct_verdict).count(),
    })
}
