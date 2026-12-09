# Seed papers

Drop your seed PDFs in this folder, then run from the repository root:

```powershell
slr --db pi.slr.sqlite explore examples\papers examples\protocol_prompt_injection.json --out-dir pi_export
```

PDFs here are ignored by git (see `.gitignore`), so copyrighted papers are never pushed.
Subfolders are fine; keep one folder per review if you run several.
