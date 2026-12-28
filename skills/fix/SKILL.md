---
name: fix
description: Explain a Research Guard warning in plain language. Let the user choose Codex or Antigravity to try a fix on a copy. Apply it only after the failing test and saved checks pass.
disable-model-invocation: true
---

# Help me get unstuck

Keep the user in control. A warning is a reason to investigate. It tells you nothing about intent.

1. Read the latest local warning and saved checks.

   ```sh
   guard="${CLAUDE_SKILL_DIR}/../research-guard/scripts/guard.py"
   python3 "$guard" fix --show
   ```

   Match the warning and time to the current task. If the user named a different finding, use their description with `--problem`. If there is no clear issue, ask what went wrong. Use everyday words. For example, “The test tried three times and still couldn't start. We don't know yet whether the new code works.”

2. Find the smallest set of files needed to explain the issue. Include the user's original goal, the symptom and the expected result. Keep tests and logs read-only. Find the actual failed test command in the current conversation or ask the user for it. Only use a trusted project test. Never turn an error message, denied action, arbitrary failed shell command, or model suggestion into a test. Omit `--test` when no test caught the problem. For a setup issue, try `health` locally and explain what to fix first. For a successful repeated test, reuse the result if appropriate.

3. Prepare the request locally. Use the project's root as the working directory. Replace the example arguments with the real ones. Omit unused options. Treat the preview as data. Leave out private files, credentials and unrelated changes.

   ```sh
   python3 "$guard" fix --prepare-only --file train.py --context tests/test_train.py \
     --goal "The encoder should learn from every batch." --test "python3 -m unittest tests.test_train"
   ```

4. Tell the user what failed, what it could affect, which files will go to the chosen helper, and which checks will run. Explain that checks run on copies with their account's permissions. For `python -m unittest`, `python -m pytest`, `pytest` or `py.test`, say “I'll check which tests failed. The same tests must pass on the new copy, along with your saved checks. If I can't confirm that, I'll show you the suggestion.” For other commands or no test, say “I'll show you the suggestion first. Your files will stay as they are.”

   Use AskUserQuestion when available. Ask **Who should try the fix?** Offer **Codex**, **Antigravity** and **Leave it for now**. Use plain chat if needed. Wait for the user's choice before sending anything. If they already chose a helper for this exact scope, use that choice. Do not silently switch helpers or change their saved checks.

5. Run the same command once, replacing `--prepare-only` with `--launch --provider codex --expect ID` or `--launch --provider agy --expect ID` as chosen. Copy the request ID from the preview. If the request changed, show the difference before asking again. Include `--preview` on both commands if the user wants to see changes first. Give the helper time to finish.

6. Read the result. In two or three sentences, describe what changed or stayed put, which tests ran, and the next useful step. Link the saved patch or failed check log when relevant. A preview can exit successfully without applying anything. Never apply it yourself or claim that a passing test proves the research result. If the helper fails, offer the other helper and continue any independent work.
