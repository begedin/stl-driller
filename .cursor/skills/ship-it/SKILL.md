---
name: ship-it
description: Prepare an STL Driller release when the user asks to ship changes. Update the version and changelog, commit, push, and deploy to Fly with the CLI.
---

# Ship STL Driller

Follow the scope of the request. Get explicit user approval before you start a release or deployment. After a failed deployment, diagnose the cause and get fresh approval before you retry.

1. Use a patch version for fixes and small changes. Use a minor version for new features. Use a major version only when the user requests it. Reuse an appropriate pending version bump. Otherwise, run `npm version patch --no-git-tag-version` (or use the required increment). Check the version in `package.json` and both root version fields in `package-lock.json`.
2. Move the relevant entries from `Unreleased` in `CHANGELOG.md` to a section for the new version. Add any missing changes. Use `[FIX]` for fixes and `[CHANGE]` for other changes.
3. Check the release diff. For application changes, run `npm run test:unit -- --run` and `npm run build`. Reuse successful checks from the current session when their inputs still match. Stage only the intended changes and commit them with the version in the subject.
4. Check the workflows before you push to the configured upstream. While Fly Deploy is the only push workflow on `main`, include `[skip ci]` in the release commit body for a direct CLI deployment. This prevents a second deployment. If other required checks use that trigger, preserve those checks and resolve the duplicate deployment trigger before the push. Use a normal push. Resolve a rejected push before you deploy.
5. From a clean checkout of the pushed commit, run `flyctl deploy --remote-only --app stldriller` with the repository's `fly.toml`. Check `flyctl status --app stldriller` and verify the affected behavior at `https://stldriller.fly.dev/`.

Report the version, commit, branch, and verified deployment result. If a step fails, report the last completed step and the cause.
