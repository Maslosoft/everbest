# Repository instructions

Use the README and the current task to identify the project goal and its vocabulary. Check the package manifests, build scripts and nearby code for supported runtimes, dependencies and commands. Apply language- and framework-specific rules below only to components that use them.

## Design and code style

- Keep the implementation simple. Apply SOLID principles where they clarify responsibilities. Reuse an existing model, service or component when it already owns the behavior being changed.
- Make the contracts between components explicit. Give configuration, domain objects and public results named types where the language supports them. Use the same domain terms in code, tests and documentation.
- Declare each configuration option and its default on the configuration type. Read known fields directly. A missing required field should fail clearly at the point where configuration is loaded.
- If the project uses configuration presets, load them through the same configuration type as the application. Keep overrides explicit so a reader can see which values differ from the defaults.

## Python

- Use the Python version declared by the project and run commands with its configured interpreter. For a repository with a `venv/` environment on Unix, use `venv/bin/python`. Preserve existing environments. Recreate one only when the task calls for it.
- Use type hints for parameters, return values and fields. Access members of project-owned types directly. If a member belongs to the contract, declare it on the owning type. Reserve `getattr`, `hasattr` and casts for genuinely dynamic inputs.
- Name modules in `snake_case` and classes in `PascalCase`. For example, put `MyClass` in `my_class.py`. Keep `__init__.py` simple and avoid `__all__` as a workaround for ambiguous imports.
- Use `unittest` for unit tests in new Python projects. Follow the established test runner in an existing repository.
- In the absence of a formatter setting, use roughly 150 characters as a soft line limit. Keep a call on one line when its arguments are easy to read together.

## API and frontend

- For endpoints returning structured data, return instances of concrete response types. Define the fields once on the response model and let the framework serialize it at the HTTP boundary.
- In React, keep components focused on one responsibility. Keep reusable presentation components independent of fetching and application state when their callers can supply the data.
- After changing the frontend or a contract it consumes, run the project's frontend build as well as the relevant tests.

## Data handling

This project runs without a database. Use the inputs and outputs defined by the feature, such as function arguments, streams or local files. Keep transient state in memory. Add file persistence only when data must survive between runs. Keep the application and its tests runnable without a database service, ORM or migration step.

## Documentation and implementation instructions

- As you work on a feature, update the relevant documentation in `docs/`. Prefer Markdown. Use HTML when the layout requires it. Use imports found under `docs/` to identify referenced symbols. Verify their import paths and usage in the source code.
- Keep task descriptions in `docs/instructions/` current when the implementation changes the described behavior. Before implementing a task from a file, check its first line. An initial `IMPLEMENTED` means the task is complete. A later instruction may reference it for context or request a specific revision.
- Run the relevant tests and builds before marking the task complete. After implementing a feature, add a short report at `docs/reports/YYYY-MM-DD.feature-slug.md` describing the change and how it was verified. Record any check that could not be run.
- For a completed file-based instruction, prepend `IMPLEMENTED` on line one and the actual completion date in ISO format on line two. Leave a blank line before the original text. For example, an instruction completed on 7 November 2026 would begin like this.

```markdown
IMPLEMENTED
2026-11-07

# Add configuration presets
```
