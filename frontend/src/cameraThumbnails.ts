const storagePrefix = 'arus-jogja:thumbnail:v1:'
const jpegPrefix = 'data:image/jpeg;base64,'
const thumbnails = new Map<string, Promise<string>>()

function readThumbnail(url: string) {
  try {
    const stored = window.sessionStorage.getItem(storagePrefix + url)
    return stored?.startsWith(jpegPrefix) ? stored : null
  } catch {
    return null
  }
}

function asDataUrl(blob: Blob) {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      if (typeof reader.result === 'string' && reader.result.startsWith(jpegPrefix)) resolve(reader.result)
      else reject(new Error('Format cuplikan tidak valid'))
    }
    reader.onerror = () => reject(reader.error)
    reader.readAsDataURL(blob)
  })
}

export function getCameraThumbnail(url: string): Promise<string> {
  const existing = thumbnails.get(url)
  if (existing) return existing

  const stored = readThumbnail(url)
  if (stored) return Promise.resolve(stored)

  const request = fetch(url)
    .then(response => {
      if (!response.ok) throw new Error('Cuplikan gagal dimuat')
      return response.blob()
    })
    .then(asDataUrl)
    .then(image => {
      try {
        window.sessionStorage.setItem(storagePrefix + url, image)
      } catch {
        // The in-memory cache still works if storage is blocked or full.
      }
      return image
    })
    .catch(error => {
      thumbnails.delete(url)
      throw error
    })

  thumbnails.set(url, request)
  return request
}
