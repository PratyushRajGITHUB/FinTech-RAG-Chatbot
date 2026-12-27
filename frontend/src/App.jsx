
import { useState } from "react";
import "./App.css";

function App() {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);

  const sendMessage = async () => {
    const userQuestion = question.trim();

    if (!userQuestion || loading) {
      return;
    }

    setMessages((prev) => [
      ...prev,
      {
        type: "user",
        text: userQuestion,
      },
    ]);

    setQuestion("");
    setLoading(true);

    try {
      const response = await fetch("https://fintech-rag-chatbot.onrender.com/chat", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            question: userQuestion,
          }),
        }
      );

      if (!response.ok) {
        throw new Error("API request failed");
      }

      const data = await response.json();

      setMessages((prev) => [
        ...prev,
        {
          type: "bot",
          text: data.answer,
          sources: data.sources,
        },
      ]);
    } catch (error) {
      console.error("Chatbot connection error:", error);

      setMessages((prev) => [
        ...prev,
        {
          type: "bot",
          text: "Sorry, I couldn't connect to the chatbot server. Please try again.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <header>
        <h1>FinTech Support Assistant</h1>
        <p>Ask questions about banking, loans, payments, and more.</p>
      </header>

      <main className="chat-container">
        <div className="chat-messages">
          {messages.length === 0 && (
            <div className="welcome">
              <h2>Hello! 👋</h2>
              <p>How can I help you today?</p>
            </div>
          )}

          {messages.map((message, index) => (
            <div
              key={index}
              className={`message ${message.type}`}
            >
              <p>{message.text}</p>

              {message.sources && message.sources.length > 0 && (
                <div className="sources">
                  <strong>Sources:</strong>
                  <ul>
                    {message.sources.map((source, i) => (
                      <li key={i}>
                        {typeof source === "string"
                          ? source
                          : `${source.source}, Page ${source.page}`}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          ))}

          {loading && (
            <div className="message bot">
              Searching documents and generating answer...
            </div>
          )}
        </div>

        <div className="chat-input">
          <input
            type="text"
            placeholder="Ask your banking question..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && sendMessage()}
          />

          <button onClick={sendMessage} disabled={loading}>
            {loading ? "Wait..." : "Send"}
          </button>
        </div>
      </main>

      <footer>
        AI-powered customer support using FinTech documents
      </footer>
    </div>
  );
}

export default App;
