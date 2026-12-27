# ContentsOnly desktop

Launch **ContentsOnly-GUI** from the extracted Windows or Linux folder.
The portable client stores preferences, drafts and session progress in
`data/` beside the executable. Extract to a writable folder. Keep this
directory when updating and close the application before copying it.
Input and output paths in sessions are absolute. Keep photos and results
outside the application folder if you plan to remove the application.

For a Python installation use `python -m pip install -e ".[gui,onnx]"`
and run `contentsonly gui`. This client uses per-user application storage.
The ONNX runtime contains no weights. See [model selection](python-api.md#models-and-failures).

Switch between Russian and English below the theme button. System file pickers
may follow the OS language. The left rail opens sessions and read-only folder
preview. Open the review queue from the active session card. F11 toggles full screen.

## Sessions

1. Choose a detector and JPEG quality for new batches. Use **New batch**.
2. Select the originals folder. For a folder named `Book`, Archive suggests
   `Book_cropped` beside it. Check both folders before starting.
   When a session exists for the same source, **Continue session** opens
   the selected saved state without repeating detection. The most recently
   used session is selected first. **Create new session** starts a separate
   batch with the current settings. Suggested names skip existing paths and
   destinations reserved by other sessions, e.g. `Book_cropped_2`,
   `Book_cropped_3`. Starting the batch reserves the suggested folder.
   You can also choose a separate empty folder.
   Sources and destinations must differ, including via symlinks.
3. **Start processing** runs a safe CPU batch. No calibration is required.
   Existing outputs are never replaced. The client can decode one extra
   image in memory while processing the current image. Detection and saving
   remain sequential. Stop finishes the current image and discards any
   prefetched image without processing or saving it.
4. Use **Start review** for withheld images. After the first manual decision
   the button changes to **Continue review**. Only confirmation writes them.
5. Double-click a recent entry or choose **Open selected** to resume.
   Opening reads the saved inventory without checking every
   checksum. Use **Refresh and resume** to verify files, recover interrupted
   work and process new images with the frozen settings.
6. **Confirmed** shows manual decisions. Select **Edit frame** to return one
   to review. **Undo last confirmation** returns the most recent decision
   recorded with ordering information. Older sessions support selection by
   image. Both actions verify the original and result, move the previous result
   into a private `.contentsonly-*` subfolder of the destination and restore
   the accepted rectangle as an editable draft. Backups remain on disk.

Archive manages session data in local application storage. Sessions stay in
**Recent sessions** until explicitly removed. **Delete session** asks for
confirmation and clears the selected session's progress, review position and
drafts. It keeps source images, output files, backups and archives. Older
externally stored sessions offer **Remove from list** only, preserving their
data for use by other clients.

**Create .zip archive** exports the active session under the original filenames.
Saved files are included byte for byte. Unchanged images use the originals.
For pending reviews and detection misses, accept the warning to include originals.
Export ignores drafts and leaves the queue intact. Missing or modified inputs,
conflicting results and processing errors block export. Choose a new ZIP name
on a filesystem supporting hard links. The default name is the destination
folder name plus `.zip`. The session card counts saved session files only,
excluding backups. The ZIP preview estimates size from the file payloads.
The completion dialog includes the actual archive size including ZIP headers.

## Editor

Review opens in Compare and keeps the selected view while moving between images.
**Confirm all** asks before saving every remaining frame, including deferred
images. It uses edits where available and the proposal otherwise. Inspect
proposals first. Stopping or encountering a conflict keeps completed decisions
and leaves the rest in the queue. Saving runs in the background. New batches
can cache up to 192 MiB of encoded proposals in RAM for the active session.
Uncached or modified frames are encoded on demand without repeat inference.

Drag a handle, side or the interior of a frame. Scroll to zoom around the cursor
and middle-drag to pan. Green shows the selected rectangle. The dashed blue
outline shows the original proposal after edits, not a segmentation mask.

| Shortcut | Action |
| --- | --- |
| E / O / P / C | Frame, original, result or side-by-side comparison |
| X | Toggle Compare and Frame |
| 0 / 1 | Fit or actual pixels |
| Ctrl+Z / Ctrl+Shift+Z | Undo or redo an edit on the current image |
| F / R | Select full frame or restore the original proposal |
| Left / Right | Navigate |
| S | Move the current item to the back of this review pass |
| Enter | Confirm and advance in review mode, except in original view |
| Escape | Return to sessions |

Full-frame confirmation copies the original bytes.
**Browse folder** is read-only and its edits last only in memory.
