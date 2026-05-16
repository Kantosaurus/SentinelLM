use sentinellm_core::Verdict;

/// Most restrictive verdict wins. ALLOW only when both ALLOW.
pub fn dual_key_decision(neural: &Verdict, symbolic: &Verdict) -> Verdict {
    if *neural == Verdict::Allow && *symbolic == Verdict::Allow {
        return Verdict::Allow;
    }
    if neural.severity() >= symbolic.severity() {
        neural.clone()
    } else {
        symbolic.clone()
    }
}
