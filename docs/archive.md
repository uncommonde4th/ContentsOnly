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

## Settings

Open the gear on the left rail to change language, system or manual theme,
startup session, the in-memory proposal cache, model directory, JPEG quality,
output suffix, review mode, frame appearance and the comparison shortcut.
Changes to processing defaults affect new sessions. A warning below 60%
indicates strong JPEG compression. It does not change detector confidence.

Automatic ZIP export is off by default. When enabled, completing manual review
creates a sibling ZIP if there are no unresolved files. Existing names receive
numeric suffixes. The Diagnostics tab checks installed model hashes on request
and exports package and model information with aggregate session counts.
The export excludes image data, file paths and names of source documents.
A matching hash confirms integrity, not detection accuracy.

## ZIP input

In **New batch**, use **Browse** to open a ZIP or **Select folder** to use
the highlighted folder (or the current folder). ZIP processing includes
supported images in subfolders. The client flattens paths and adds suffixes
such as `_2` to duplicate filenames. It never writes to the original ZIP.

Each ZIP session keeps a private extracted copy for review and resume.
Start a new session to import a changed archive. Delete the session to
release the space. Deletion stops if copies were changed or files added.
Allow space for both extracted images and results. The limits are 100,000
images, 512 MiB per image and 32 GiB total, with 64 MiB reserved on the
extraction volume. Encrypted images, links and unsafe paths are rejected.

## Queue multiple batches

Open **Queue**, select **Add folders or ZIPs**, then use Ctrl or Shift to
select multiple entries. Use **Select folder** for folders or **Open** for
ZIPs. Add more sources from other locations before pressing **Start**.
Each entry uses the model and JPEG quality selected when added. The queue
always creates separate sessions and picks free sibling output names.
To continue an existing session, use **Recent sessions** instead.

Hide the queue to review a completed session during the next batch.
Double-click a completed row to open it. **Pause after batch** lets the
current batch finish. Remove waiting rows with **Remove**. Started sessions
persist. Waiting jobs are local to the running application.

## Gallery and selection

Open **Gallery** on the active session. Filter by outcome or deferred state,
search filenames, or jump to the original session number. **Next pending**
wraps around the list. **Show folder** opens the containing directory.
Thumbnails show the saved result when available and the input otherwise.
The gallery recalls the last image visited in the session editor.

Double-click a saved image and use **Edit frame** to move it back to review.
This works for automatic crops too. The application verifies the original
and saved file and retains a backup. Reset restores the stored proposal.
For an unchanged or missed input without an output, opening it offers to
start review with the stored bounds or full frame.

Use Ctrl to toggle items or Shift to select a range. Changing the filter
clears the selection. **Confirm** accepts pending drafts or proposals,
**Keep originals** saves full frames, and **Return to review** reopens
completed items. Check the selection before confirming. Each successful
change persists independently if another item fails or processing stops.
**Export ZIP** includes only selected files and requests confirmation before
including unreviewed originals. Resolve errors with **Refresh and resume**.

## Sessions

1. Choose a detector and JPEG quality for new batches. Use **New batch**.
2. Select a folder or ZIP. For `Book` or `Book.zip`, Archive suggests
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
   to review. **Gallery** also supports automatic results. Returning a saved
   file to review verifies the original and result, moves the previous result
   into a private `.contentsonly-*` subfolder of the destination and restores
   the accepted rectangle as an editable draft. Backups remain on disk.

Archive manages session data in local application storage. Sessions stay in
**Recent sessions** until explicitly removed. **Delete session** asks for
confirmation and clears the selected session's progress, review position and
drafts. It keeps source images, output files, backups and archives. Older
externally stored sessions offer **Remove from list** only, preserving their
data for use by other clients.

**Create .zip archive** exports the active session under the original filenames.
Saved files are included byte for byte. Unchanged images without saved outputs use the originals.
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
| Ctrl+G | Jump to a number in the current editor list |
| F8 | Next pending image, wrapping at the end |
| S | Move the current item to the back of this review pass |
| Enter | Confirm and advance in review mode, except in original view |
| Escape | Return to sessions |

Full-frame confirmation preserves the full image dimensions and applies the
session JPEG quality to JPG and JPEG outputs. Re-encoding can change pixel
values and remove metadata. Quality is not a target file size. Other formats
are copied byte for byte.
**Browse folder** is read-only and its edits last only in memory.
