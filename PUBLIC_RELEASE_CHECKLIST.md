# Public release checklist (manual review required)

- [ ] Inspect EVERY file before `git add` or publication.
- [ ] Confirm this clean-room code is permitted for release by all authors/institution.
- [ ] Add a suitable LICENSE with permission from rights holders; otherwise defaults remain all-rights-reserved.
- [ ] Do not add any project source code, environment files, model checkpoints, private paths, credentials, data, survey responses, or participant-identifying information.
- [ ] Remove any accidental data from Git history; do not rely only on `.gitignore`.
- [ ] Run tests and synthetic comparison on an independent clean Python environment.
- [ ] Inspect CSV outputs; treat them as new synthetic examples, not paper's original results.
- [ ] Confirm exact public URL/tag/commit/DOI and whether an archive is permanently accessible.
- [ ] Only after release, change paper's Data and Code Availability statement to identify this specific reference repository and state precisely what it reproduces.
- [ ] Keep original DFEW and IDRiD dataset licenses, checkpoint permissions, and source code rights separate.
- [ ] Verify IEEE Access manuscript disclosure and AI/code-generation disclosure rules with coauthors.
