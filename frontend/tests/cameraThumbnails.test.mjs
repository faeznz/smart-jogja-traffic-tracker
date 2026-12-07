import assert from 'node:assert/strict'
import { test } from 'node:test'

test('shares pending thumbnails, persists across reloads, and retries failed requests', async t => {
  const storage = new Map()
  globalThis.window = {
    sessionStorage: {
      getItem: key => storage.get(key) ?? null,
      setItem: (key, value) => { storage.set(key, value) },
    },
  }
  globalThis.FileReader = class {
    async readAsDataURL(blob) {
      this.result = `data:${blob.type};base64,${Buffer.from(await blob.arrayBuffer()).toString('base64')}`
      this.onload()
    }
  }
  let calls = 0
  const mockFetch = t.mock.method(globalThis, 'fetch', async () => {
    calls += 1
    if (calls === 2) return new Response(null, { status: 503 })
    return new Response(String(calls), { headers: { 'Content-Type': 'image/jpeg' } })
  })
  const { getCameraThumbnail } = await import('../src/cameraThumbnails.ts')
  const city = '/api/cameras/jalan-tugu/snapshot.jpg?source=jogjakota'
  const province = '/api/cameras/jalan-tugu/snapshot.jpg?source=jogjaprov'

  const cover = getCameraThumbnail(city)
  const card = getCameraThumbnail(city)
  assert.equal(cover, card)
  const original = await cover
  assert.equal(mockFetch.mock.callCount(), 1)

  const { getCameraThumbnail: afterReload } = await import('../src/cameraThumbnails.ts?reload')
  assert.equal(await afterReload(city), original)
  assert.equal(mockFetch.mock.callCount(), 1)

  await assert.rejects(afterReload(province))
  assert.notEqual(await afterReload(province), original)
  assert.equal(mockFetch.mock.callCount(), 3)
})
