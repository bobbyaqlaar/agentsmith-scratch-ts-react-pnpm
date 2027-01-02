# AgentSmith Lifecycle Guardrails
## Trigger
Before writing any code or making file changes

## Instructions
- Before editing any gated file, write the design: `agentsmith design new <slug> --scope <glob>` fills in the skeleton the process gate checks.
- Answer EVERY pillar in `## Pillars` — `applies — how`, `n/a — why`, or `gap — <backlog id>`. A design that skips one is rejected.
- State the change's invariants in `## Invariants`: each a property a test can check, its independent oracle over generated cases, and the gate that enforces it. Fixing the reported example is not done.
- If any rule here cannot be followed for this change, STOP and ask the owner for permission to deviate. Record it in `## Deviations` with the approval id the owner produces by running `agentsmith approve` at a terminal. You cannot approve it yourself, and no code in that design's scope may be committed until it is approved.
- List every package the change adds, direct and transitive, in `## Dependencies`.
- After building: review passes against the levers doc until a pass finds 0, then a complete `## Sign-off` block. Both are checked by the gate.
- Read the knowledge graph's impact list for a change before opening files; open only what it names and what they import.
- Search before reading, and read the part of a large file you need, not the whole file.
- Do not print large outputs into the session: filter, count or tail them first.
- One slice per session: commit when it is done and start a fresh session for the next. Each commit records what its session spent (`Agent-Tokens:`).
- (Requirements and Design) An .agent-rfc/ directory must exist. Do not modify source files unless a markdown spec exists in .agent-rfc/. Before any change, produce a step-by-step implementation blueprint.
- (Build Architecture (Ponytail)) Run a 5-step analysis before creating new files: (1) does this already exist? (2) is there a native library? (3) what is the minimal change? (4) what does this affect? (5) are there downstream graph dependencies? No unapproved third-party dependencies.
- (Testing Guardrails) Every logical change requires a corresponding unit or integration test. Never clear or skip existing tests to force green coverage. Test the property, not the reported example: expected values come from an oracle that shares no code with the fix, over generated cases. A list is mutation-checked one entry at a time. Tests run on the tree that will be pushed, and every claim names its test.
- (Operations and Self-Improvement) On every session start, read .agent-history.log to avoid repeating past mistakes. After two consecutive identical tool failures, log MAJOR, halt, and escalate.
- (Interface Constraints (Caveman Compression)) Default to code blocks, data structures, terminal commands and variables. Skip pleasantries, preambles and meta-summaries — they cost tokens and add nothing. This removes filler; it does not withhold judgement. Always say, in plain sentences, what failed and why you think so, a risk you are taking, an assumption you had to make, or the reason you stopped. Pillar 5 tells you to escalate after two identical failures, and an escalation nobody can read is not an escalation. Terse by default, explicit when something is wrong.
- OTel endpoint: http://localhost:6006/v1/traces
- Owner: unknown@unknown | Project: scratch-ts-react-pnpm
