# Working on AETHON

## Use pstack

Follow [pstack](https://github.com/cursor/plugins/tree/main/pstack) for every code change. Start from its `poteto-mode` skill, which picks the playbook for the task.

- Install it with `/plugin marketplace add cursor/plugins`, then `/plugin install pstack@cursor-plugins`.
- Start a task with `/pstack:poteto-mode`.
- If the skill can't be invoked, read `skills/poteto-mode/SKILL.md` and the playbook it names from the installed plugin or the link above, and follow them.

These matter most here:

- Remove code before adding any, and make the smallest change that solves the problem.
- Don't write comments that explain the code. Rename or restructure it instead. Docstrings give units and the reasons code can't show.
- When you change an internal function, update every caller and delete the old version.

## Keep results reproducible

A refactor must not change any number. Run the same sweep and preprocessor inputs before and after, and compare the CSVs byte for byte.

```bash
pip install -e '.[dev]'
pytest
```

Text printed to the terminal must be ASCII, because Windows consoles fail on other characters.

## Commits

The author and committer are the repository owner only. Never add `Co-Authored-By`, `Claude-Session`, "Generated with" or any other agent line to a commit or pull request.
