# Revision summary

The report was revised in place from the existing eight-chapter source while preserving the original report folder, logs, checkpoints, and video evidence.

- Expanded Chapters 2–4 and 7 with evidence-based research provenance, PPO exploration/exploitation mechanics, the exact implemented reward terms, MDP dimensions, action mapping, termination logic, and limits on causal interpretation.
- Added research-to-implementation, MDP, exploration-metric, and earlier-versus-final configuration tables.
- Added two training-evidence plots and six implementation diagrams; retained the existing experiment and independent-evaluation figures.
- Inspected `FINAL_STABLE_WALKING.zip` and checked its selected candidate evidence against the extracted run: there is no verified stable-walking checkpoint. All 100 common independent-evaluation trials fell from excessive pitch, had zero success, negative forward velocity/displacement under positive commands, and lasted about 0.6 seconds. The selector chose `step_8192.pt` under a tie-broken failure heuristic, not as a stable model.
- The final training summary records 29,696 completed steps, while `latest_model.pt`/`final_model.pt` checkpoint metadata is at 24,576 steps. The evaluation selector chose `step_8192.pt` (also aliased as `best_stable_walking_model.pt`), which fell in all 10 selection episodes. The last 5,120 logged training steps are therefore not represented by the latest saved checkpoint.
- Preserved actual MuJoCo videos and their metadata. They record failures and are not presented as successful walking.

The sample PDF `23RAI402_ProjectReport_Content Sample.pdf` was not present in the supplied attachments or accessible workspace. Matching its page design therefore remains unverified. Student, registration, guide, certificate, and acknowledgement details remain placeholders because verified values were not supplied. Page-numbered contents were not validated against the unavailable sample template.

No training was run and no model weights or source experiment evidence were changed.
