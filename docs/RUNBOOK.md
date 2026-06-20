# CivicAssist — Staff Runbook

## Daily Operation (No Developer Required)

### Adding New Policy Documents

1. **Prepare PDFs**
   - Save new policy PDFs to the `data/documents/` folder
   - Use descriptive filenames (e.g., `Employee_Handbook_2026.pdf`)
   - Ensure PDFs are text-based (not scanned images)

2. **Run Ingestion**
   ```bash
   python scripts/ingest_documents.py
   ```
   - The script automatically skips unchanged files
   - Wait for completion (1-5 minutes per 100 pages)

3. **Verify**
   - Check the ingestion summary for errors
   - Ask a test question to confirm new data is searchable

### Monitoring System Health

- Check `/api/stats` endpoint or use the health check:
  ```bash
  curl http://localhost:8000/health
  ```
- Review flagged answers (those marked `needs_supervisor_review`)

### Handling Flagged Answers

Answers flagged for supervisor review should be:
1. Reviewed for factual accuracy
2. Corrected if wrong
3. Used to improve the evaluation harness

### Common Issues

| Issue | Solution |
|-------|----------|
| "No documents found" | Add PDFs to `data/documents/` and run ingestion |
| Scanned PDFs not searchable | Use OCR tool first, then re-ingest |
| Wrong answers | Check PDF quality and re-ingest if needed |
| Slow responses | Large PDFs take time; consider splitting |
| API errors | Verify `ANTHROPIC_API_KEY` is set |

## Updating the Evaluation Harness

When new policies are added, update `tests/eval_harness.py` with new Q&A pairs to maintain accuracy standards.

## Contact
- Tech Lead: [YOUR CONTACT]
- Policy Coordinator: [YOUR CONTACT]
