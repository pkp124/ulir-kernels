# How work gets done

This is [moe-v's process](https://github.com/pkp124/moe-v/blob/main/docs/process.md), with design documents in place of its ADRs and this repository's own checks.

GitHub issues hold the state of the project. An agent can read an issue, see which step is next, do it, and leave the issue ready for whoever continues.

```mermaid
flowchart LR
    p["Plan"] --> d["Design"] --> i["Implement"] --> r["Review<br/>by another agent"] --> m["Merge<br/>Phani decides"]
    r -- "problems found" --> i
    d <-. "open choice" .-> ph["Ask Phani"]
    m -- "follow-up issues" --> p
```

## Steps

An open issue has one `step:` label, which names the step to do next. Write each result in the issue before moving the label.

| Step | Do | Finished when |
| --- | --- | --- |
| `step: plan` | Complete the issue description: goal, idea, areas that change, tests, dependencies and a "done when" checklist. | Another agent could start from the issue alone. |
| `step: design` | Comment with the detailed solution: interfaces, data layout, edge cases, and the test for each "done when" item. | No choice is left open. |
| `step: implement` | Write the code and tests, and run the checks in [AGENTS.md](../AGENTS.md#testing-expectations-by-change-type). Open a pull request with `Closes #N`, or `Part of #N` if more will follow. Note any departure from the design in the issue. | CI passes. |
| `step: review` | Get an independent review, as described below. | The review finds nothing that must change. |
| `step: merge` | Prepare the merge and ask Phani, as described below. | The steps after the merge are done. |

Split an issue that needs more than one or two pull requests.

## Picking up work

1. Finish leftovers first:
   - A closed issue that still has `step: merge` needs its cleanup.
   - A `needs phani` issue that Phani has answered, or whose pull request has merged, can continue. Remove the label and carry on with it, even if it says `in progress`.
2. Go to the lowest-numbered milestone with open issues. Take its lowest-numbered issue that is not `blocked`, `in progress` or `needs phani`. If there is none, tell Phani what the milestone is waiting for. When a milestone has no open issues left, tell Phani and ask before starting the next one.
3. Add `in progress` and comment that you are starting. If someone else's claim came first, pick another issue.
4. Read the whole issue, then carry on from its `step:` label.
5. If you stop early, comment with what is done and what is left, and remove `in progress`.

A claim with no activity on the issue or its pull request for 24 hours can be taken over, even though it says `in progress`. Say so in a comment.

Whoever writes "Depends on" adds `blocked` if any issue listed there is still open.

## Asking Phani

Design continues straight into code unless a choice belongs to Phani: a trade-off, a change to a requirement or an approved design document, or anything that can't be undone. Then:

1. Comment with the question, the options and a recommendation.
2. Add `needs phani`, and ask in the project chat too.
3. Copy the answer into the issue, and remove the label.

A lasting decision also gets a [design document](design/README.md), or a change to the one it belongs to.

## Review

The reviewer is a new agent that has not seen the implementer's conversation. Give it only the issue, the design comment and the pull request. It:

- checks every "done when" item and the design against the code
- builds and runs the tests itself, and looks for cases they miss
- comments on the pull request, starting with "Independent review: pass" or "Independent review: changes needed", and lists what must change separately from suggestions

If something must change, set the issue back to `step: implement`, fix it, and have the new commits reviewed. If two rounds don't settle it, ask Phani.

## Merge

Before asking Phani:

1. Update the docs and design documents in the same pull request.
2. Open an issue for each follow-up. Give it a milestone only if the milestone can't pass without it. Otherwise leave the milestone empty for Phani to decide.
3. Comment on the issue with what changed, how it was tested, and links to the follow-ups.
4. Add `needs phani`.

Phani merges, or tells an agent to. Squash into one commit. If Phani wants changes instead, set the issue back to `step: implement` or `step: design` and remove `needs phani`.

After the merge:

1. Delete the branch. If another pull request targets it, point that one at `main` first.
2. Remove `blocked` from issues that no longer wait for anything.
3. Remove the `step:`, `in progress` and `needs phani` labels from the issue. If the pull request was only `Part of` it, leave the issue open and add the label for its next step.

## Small changes

A change that affects no behaviour, such as a typo, wording or a small build fix, needs only a pull request with the `small` label. A change to an operation, a pass, a kernel, a layout, an interface or what a test checks always needs an issue.

## Public by default

This repository is public. Keep personal details, credentials and private links out of issues and comments.

## Later stages

Today Phani starts the work by asking for the next issue. More is added only when it's needed:

| Stage | Adds | Starts when |
| --- | --- | --- |
| 2 | A scheduled agent that takes one issue at a time, and a check that blocks pull requests with neither an issue nor `small` | Three issues finish without Phani correcting the process |
| 3 | Several agents at once | One at a time is too slow |
