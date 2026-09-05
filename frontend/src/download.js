/**
 * Save a Blob to the user's downloads.
 *
 * The anchor is attached to the document and the object URL is revoked on a
 * later task: revoking synchronously after click() can cancel the download in
 * some browsers, since the fetch of the blob URL has not started yet.
 */
export function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.style.display = 'none'
  document.body.appendChild(anchor)
  anchor.click()
  window.setTimeout(() => {
    anchor.remove()
    URL.revokeObjectURL(url)
  }, 0)
}
