import './style.css'

document.querySelector('#app').innerHTML = `
<main class="shell">
  <header class="topbar">
    <div class="brand"><span class="brand-mark">✦</span><span>Orbit</span></div>
    <div class="status"><span class="status-dot"></span> Local model online</div>
    <button id="clear" class="clear-button" type="button">Clear chat</button>
  </header>
  <section class="conversation" aria-live="polite">
    <div class="intro">
      <p class="eyebrow">PRIVATE AI ASSISTANT</p>
      <h1>A calmer way to think.</h1>
      <p class="subtitle">Ask anything. Your conversation stays on this machine.</p>
    </div>
    <div id="messages" class="messages">
      <article class="message assistant"><div class="avatar">✦</div><div><p class="message-label">Orbit</p><p>Hello. What would you like to explore?</p></div></article>
    </div>
  </section>
  <form id="chat-form" class="composer">
    <label class="sr-only" for="message">Message Orbit</label>
    <textarea id="message" rows="1" placeholder="Message Orbit..." autocomplete="off"></textarea>
    <button id="send" type="submit" aria-label="Send message" title="Send message">↑</button>
    <p class="hint">Enter to send <span>•</span> Shift + Enter for a new line</p>
  </form>
</main>
`

const form = document.querySelector('#chat-form')
const input = document.querySelector('#message')
const messages = document.querySelector('#messages')
const send = document.querySelector('#send')
const clear = document.querySelector('#clear')

function addMessage(text, role) {
  const message = document.createElement('article')
  message.className = `message ${role}`
  message.innerHTML = role === 'assistant'
    ? `<div class="avatar">✦</div><div><p class="message-label">Orbit</p><p></p></div>`
    : `<div><p class="message-label">You</p><p></p></div>`
  message.querySelector('p:last-child').textContent = text
  messages.append(message)
  message.scrollIntoView({ behavior: 'smooth', block: 'end' })
}

form.addEventListener('submit', async (event) => {
  event.preventDefault()
  const text = input.value.trim()
  if (!text || send.disabled) return
  addMessage(text, 'user')
  input.value = ''
  send.disabled = true
  send.textContent = '…'
  try {
    const response = await fetch('http://localhost:8000/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ message: text })
    })
    const data = await response.json()
    if (!response.ok) throw new Error(data.detail || 'The assistant could not respond.')
    addMessage(data.answer, 'assistant')
  } catch (error) {
    addMessage(error.message, 'assistant error')
  } finally {
    send.disabled = false
    send.textContent = '↑'
    input.focus()
  }
})

input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault()
    form.requestSubmit()
  }
})

clear.addEventListener('click', () => {
  messages.innerHTML = '<article class="message assistant"><div class="avatar">✦</div><div><p class="message-label">Orbit</p><p>Hello. What would you like to explore?</p></div></article>'
  input.focus()
})
