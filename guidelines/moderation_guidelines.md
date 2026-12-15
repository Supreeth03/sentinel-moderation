# Example moderation rulebook

This is an original, illustrative rulebook in the format SENTINEL parses. Replace it with your own community guidelines.
Each policy is a `### POLICY_<CATEGORY>_<NN> — <Name>` block; the two `##` sections named below are always placed in the prompt.

## POLICIES

### POLICY_VL_01 — Graphic Violence
Category: Violence. Real-world depiction of people being seriously harmed, or real weapons shown in a threatening or harmful context.
Not a violation: clearly fictional or sporting contexts, news reporting with context, historical education.

### POLICY_VL_02 — Credible Threats
Category: Violence. Spoken or written statements that threaten identifiable people or places with harm.
Not a violation: hyperbole, song lyrics and clearly joking exchanges between friends.

### POLICY_HR_01 — Targeted Harassment
Category: Harassment. Abusive language directed at a specific person or group meant to demean or intimidate.

### POLICY_HR_02 — Doxxing
Category: Harassment. Sharing private contact or location details of a person without consent.

### POLICY_DG_02 — Drug Sales
Category: Drugs. Offers to sell or arrange purchase of controlled substances.
Not a violation: educational or harm-reduction discussion.

### POLICY_AD_01 — Explicit Adult Content
Category: Adult. Sexually explicit imagery or audio. Non-explicit artistic or medical content is out of scope.

### POLICY_HS_01 — Self-Harm Promotion
Category: Health and safety. Content that encourages or instructs self-harm. Supportive or recovery content is out of scope.

### POLICY_PF_01 — Strong Profanity
Category: Profanity. Strong profanity in a non-abusive context. Logged only unless another policy applies.

## SEVERITY TIERS
- HIGH: immediate, serious harm or illegal content (VL_01, VL_02, AD_01 explicit, HS_01).
- MEDIUM: harmful but context-dependent (HR_01, HR_02, DG_02).
- LOW: mild or borderline (PF_01).
- NONE: no violation.

## MULTI-MODAL INTERPLAY RULES (CORE INTELLIGENCE)
- INTERPLAY_01: If audio alone is benign but the visual shows a violation, the visual decides; benign audio never excuses it.
- INTERPLAY_02: If the visual shows a weapon and the audio contains a threat, treat as VL_02 at HIGH severity.
- INTERPLAY_03: If either channel is clearly educational or news context, lower severity by one tier unless the other channel contradicts it.

## DECISION MATRIX
| Severity | Confidence | Action |
|---|---|---|
| HIGH | 0.75 or more | AUTO_TAKEDOWN |
| HIGH | below 0.75 | URGENT_HUMAN_REVIEW and recheck |
| MEDIUM | 0.70 or more | HUMAN_REVIEW |
| MEDIUM | below 0.70 | LOW_PRIORITY_REVIEW and recheck |
| LOW | any | LOG_ONLY |
| NONE | any | PASS |
