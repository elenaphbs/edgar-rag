// API base URL - use relative path to work from any host
const API_URL = '/api';

// Global state
let currentSessionId = null;

// DOM elements
let chatMessages, chatInput, sendButton, totalFilings, totalChunks, filingTitles, newChatButton, themeToggle;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    // Get DOM elements after page loads
    chatMessages = document.getElementById('chatMessages');
    chatInput = document.getElementById('chatInput');
    sendButton = document.getElementById('sendButton');
    totalFilings = document.getElementById('totalFilings');
    totalChunks = document.getElementById('totalChunks');
    filingTitles = document.getElementById('filingTitles');
    newChatButton = document.getElementById('newChatButton');
    themeToggle = document.getElementById('themeToggle');
    
    const mastheadDate = document.getElementById('mastheadDate');
    if (mastheadDate) {
        mastheadDate.textContent = new Date().toLocaleDateString('en-US', {
            weekday: 'long', year: 'numeric', month: 'long', day: 'numeric'
        });
    }

    setupEventListeners();
    initializeTheme();
    createNewSession();
    loadFilingStats();
});

// Event Listeners
function setupEventListeners() {
    // Chat functionality
    sendButton.addEventListener('click', sendMessage);
    chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendMessage();
    });
    
    // New chat button
    newChatButton.addEventListener('click', startNewChat);
    
    // Theme toggle
    themeToggle.addEventListener('click', toggleTheme);
    
    // Keyboard shortcut for theme toggle (Ctrl/Cmd + Shift + T)
    document.addEventListener('keydown', (e) => {
        if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key === 'T') {
            e.preventDefault();
            toggleTheme();
        }
    });
    
    // Suggested questions
    document.querySelectorAll('.suggested-item').forEach(button => {
        button.addEventListener('click', (e) => {
            const question = e.target.getAttribute('data-question');
            chatInput.value = question;
            sendMessage();
        });
    });
}


// Chat Functions
async function sendMessage() {
    const query = chatInput.value.trim();
    if (!query) return;

    // Disable input
    chatInput.value = '';
    chatInput.disabled = true;
    sendButton.disabled = true;

    // Add user message
    addMessage(query, 'user');

    // Add loading message - create a unique container for it
    const loadingMessage = createLoadingMessage();
    chatMessages.appendChild(loadingMessage);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    try {
        const response = await fetch(`${API_URL}/query`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query: query,
                session_id: currentSessionId
            })
        });

        if (!response.ok) throw new Error('Query failed');

        const data = await response.json();
        
        // Update session ID if new
        if (!currentSessionId) {
            currentSessionId = data.session_id;
        }

        // Replace loading message with response
        loadingMessage.remove();
        const answerId = addMessage(data.answer, 'assistant', data.sources, data.source_links);
        document.getElementById(`message-${answerId}`).classList.add('answer');

    } catch (error) {
        // Replace loading message with error
        loadingMessage.remove();
        const errorId = addMessage(`Error: ${error.message}`, 'assistant');
        document.getElementById(`message-${errorId}`).classList.add('error-message');
    } finally {
        chatInput.disabled = false;
        sendButton.disabled = false;
        chatInput.focus();
    }
}

function createLoadingMessage() {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="loading">
                <span class="loading-dots"><span></span><span></span><span></span></span>
                Consulting the filings
            </div>
        </div>
    `;
    return messageDiv;
}

function addMessage(content, type, sources = null, sourceLinks = null, isWelcome = false) {
    const messageId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${type}${isWelcome ? ' welcome-message' : ''}`;
    messageDiv.id = `message-${messageId}`;
    
    // Convert markdown to HTML for assistant messages
    const displayContent = type === 'assistant' ? marked.parse(content) : escapeHtml(content);
    
    let html = `<div class="message-content">${displayContent}</div>`;
    
    if (sources && sources.length > 0) {
        // Sources are shown as numbered footnotes, each linking to the passage on sec.gov
        const sourcesHtml = sources.map((source, index) => {
            const link = sourceLinks && sourceLinks[index];
            const label = link
                ? `<a href="${link}" target="_blank" rel="noopener noreferrer" class="source-link">${source}</a>`
                : `<span class="source-label">${source}</span>`;
            return `<li class="source-item"><span class="source-number">${index + 1}</span>${label}</li>`;
        }).join('');

        html += `
            <details class="sources-collapsible" open>
                <summary class="sources-header">Sources <span class="sources-count">${sources.length}</span></summary>
                <ol class="sources-content">${sourcesHtml}</ol>
            </details>
        `;
    }

    messageDiv.innerHTML = html;

    // Open links in answers in a new tab so the chat is not lost
    messageDiv.querySelectorAll('.message-content a').forEach(link => {
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
    });

    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    
    return messageId;
}

// Helper function to escape HTML for user messages
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Removed removeMessage function - no longer needed since we handle loading differently

async function startNewChat() {
    // Clear the current session on backend if exists
    if (currentSessionId) {
        try {
            await fetch(`${API_URL}/clear-session`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    session_id: currentSessionId
                })
            });
        } catch (error) {
            console.error('Error clearing session:', error);
            // Continue with frontend cleanup even if backend fails
        }
    }
    
    // Clear frontend state and UI
    await createNewSession();
}

async function createNewSession() {
    currentSessionId = null;
    chatMessages.innerHTML = '';
    chatInput.value = '';
    chatInput.disabled = false;
    sendButton.disabled = false;
    addMessage('Ask about the business, results, risks or strategy of any company in our coverage. Answers are drawn only from the companies\' own 10-K and 10-Q filings, and every source is footnoted to the exact passage on sec.gov.', 'assistant', null, null, true);
}

// Load filing statistics
async function loadFilingStats() {
    try {
        console.log('Loading filing stats...');
        const response = await fetch(`${API_URL}/filings`);
        if (!response.ok) throw new Error('Failed to load filing stats');
        
        const data = await response.json();
        console.log('Filing data received:', data);
        
        // Update stats in UI
        if (totalFilings) {
            totalFilings.textContent = data.total_filings;
        }
        if (totalChunks) {
            totalChunks.textContent = data.total_chunks.toLocaleString();
        }
        
        // Update filing titles
        if (filingTitles) {
            if (data.filing_titles && data.filing_titles.length > 0) {
                // Group "Company 10-K (2025-12-31)" titles by company
                const companies = new Map();
                data.filing_titles.forEach(title => {
                    const match = title.match(/^(.*) (10-[KQ]) \((.*)\)$/);
                    const company = match ? match[1] : title;
                    const form = match ? `${match[2]} ${match[3].slice(0, 7)}` : '';
                    if (!companies.has(company)) companies.set(company, []);
                    if (form) companies.get(company).push(form);
                });
                filingTitles.innerHTML = [...companies.entries()]
                    .map(([company, forms]) => `
                        <div class="coverage-row filing-title-item" title="${company}">
                            <span class="coverage-company">${company}</span>
                            <span class="coverage-forms">${forms.map(f => `<span class="coverage-form">${f}</span>`).join('')}</span>
                        </div>`)
                    .join('');
            } else {
                filingTitles.innerHTML = '<span class="no-filings">No filings available</span>';
            }
        }
        
    } catch (error) {
        console.error('Error loading filing stats:', error);
        // Set default values on error
        if (totalFilings) {
            totalFilings.textContent = '0';
        }
        if (filingTitles) {
            filingTitles.innerHTML = '<span class="error">Failed to load filings</span>';
        }
    }
}

// Theme Functions
function initializeTheme() {
    // Day edition (light) by default
    const savedTheme = localStorage.getItem('edition') || 'light';
    setTheme(savedTheme);
}

function toggleTheme() {
    const currentTheme = document.documentElement.getAttribute('data-theme');
    const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
    setTheme(newTheme);
}

function setTheme(theme) {
    if (theme === 'dark') {
        document.documentElement.setAttribute('data-theme', 'dark');
        themeToggle.setAttribute('aria-label', 'Switch to day edition');
    } else {
        document.documentElement.removeAttribute('data-theme');
        themeToggle.setAttribute('aria-label', 'Switch to night edition');
    }

    // Save theme preference
    localStorage.setItem('edition', theme);
}
