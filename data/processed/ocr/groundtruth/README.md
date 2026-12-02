# Hand-corrected reference pages for the OCR pilot

Four pages from the hardest scans (a001 1988-3, a002 2005-3 and a021 2010-2 at about 142 ppi; the
1995-4 issue at 200 ppi). They give the character error rate on the scans that matter; the
2019-4 text layer only covers clean modern print.

For each page:

1. Open `<page>.png` (the scan at 300 dpi) and `<page>.draft.txt` side by side.
2. Save a copy of the draft as `<page>.gt.txt` and correct it against the scan, so that it
   matches the printed page character for character: DPRK spelling as printed, the leaders'
   names as printed, the line breaks don't matter.
3. Keep the article title as `# title` and the author line as `저자: ...`, as in the draft.
   Leave out running headers and page numbers. Put footnotes and captions after a line
   `=== NOTES ===`.

The drafts are Qwen3.6 pilot output after `code/01b_ocr/postcorrect.py`. Correcting a draft is
much faster than typing from scratch, but it can favour the model that wrote the draft, so
check each line against the scan rather than reading the draft for sense.
