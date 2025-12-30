import gradio as gr
import requests
import time
from typing import Tuple, List
import markdown
import threading
import json

# API endpoint configuration
API_BASE_URL = "http://localhost:8000"
API_ENDPOINT = f"{API_BASE_URL}/predict"
STATUS_ENDPOINT = f"{API_BASE_URL}/status"

# Global variables
response_text = ""
device_info = {"device": "Unknown", "gpu": False}
chat_history = []  # Store chat messages

def get_device_info():
    """Get device information from backend"""
    try:
        response = requests.get(STATUS_ENDPOINT, timeout=5)
        if response.status_code == 200:
            return response.json()
    except:
        pass
    return {"device": "Unknown", "gpu_available": False}

def query_medical_api(question: str) -> Tuple[str, str, str, str, List]:
    """
    Query the Medical QA API with performance tracking and device info
    
    Args:
        question: User's medical question
        
    Returns:
        Tuple of (formatted_response, metadata, error_message, device_info, sources)
    """
    if not question.strip():
        return "Please enter a medical question.", "Status: Empty input", "", "", []
    
    try:
        start_time = time.time()
        
        # Make API request with optimized timeout
        response = requests.post(
            API_ENDPOINT,
            json={"prompt": question},
            timeout=120  # Optimized timeout for GPU speed
        )
        
        elapsed_time = time.time() - start_time
        
        if response.status_code == 200:
            data = response.json()
            answer = data.get("response", "No response received")
            device = data.get("device", "Unknown")
            api_time_ms = data.get("response_time_ms", elapsed_time * 1000)
            
            # Extract sources from response
            sources = data.get("sources", [])
            if isinstance(sources, str):
                sources = [sources]
            
            # Format the response with better styling
            formatted_response = format_response(answer)
            
            # Create enhanced metadata
            metadata = f"""
            **📊 Response Metrics**
            - ⏱️ Total Response Time: {elapsed_time:.2f}s
            - 🖥️ Device: {device}
            - 📝 Answer Length: {len(answer)} characters
            - ✅ Status: Success
            - 🚀 Backend Processing: {api_time_ms}ms
            """
            
            device_info_str = f"**Processing on: {device}**"
            
            return formatted_response, metadata, "", device_info_str, sources
        else:
            error_msg = f"API Error {response.status_code}: {response.text}"
            return "", f"**❌ Status: Error {response.status_code}**", error_msg, "", []
            
    except requests.exceptions.Timeout:
        return "", "**❌ Status: Request Timeout**", "The API took too long to respond. Try again or check backend performance.", "", []
    except requests.exceptions.ConnectionError:
        return "", "**❌ Status: Connection Failed**", f"Cannot connect to API at {API_ENDPOINT}. Make sure the backend is running with:\n\nuvicorn api.app:app --reload", "", []
    except Exception as e:
        return "", "**❌ Status: Error**", f"An unexpected error occurred: {str(e)}", "", []

def format_response(response: str) -> str:
    """Format the response with clean styling"""
    response = response.strip()
    
    formatted_html = f"""
    <div style='
        background: linear-gradient(135deg, #ffffff 0%, #f8f9ff 100%);
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #6366f1;
        color: #1f2937;
        font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
        line-height: 1.8;
        font-size: 15px;
        box-shadow: 0 2px 8px rgba(99, 102, 241, 0.1);
    '>
        {response.replace(chr(10), '<br>')}
    </div>
    """
    
    return formatted_html

def format_sources(sources: List) -> str:
    """Format source citations nicely"""
    if not sources:
        return ""
    
    sources_html = "<div style='margin-top: 15px; padding: 12px; background: #f0f4ff; border-radius: 8px; border-left: 4px solid #8b5cf6;'>"
    sources_html += "<p style='margin: 0 0 10px 0; font-weight: 600; color: #6b21a8;'>📚 Sources:</p>"
    sources_html += "<ul style='margin: 0; padding-left: 20px; color: #5b21b6;'>"
    
    for i, source in enumerate(sources, 1):
        # Clean up source name
        source_name = source.replace(".txt", "").replace("_", " ").strip()
        sources_html += f"<li style='margin: 5px 0; font-size: 14px;'>{source_name}</li>"
    
    sources_html += "</ul></div>"
    return sources_html

def process_question(question: str) -> Tuple[str, str, str, str]:
    """Process question and return formatted response with metrics and sources"""
    response, metadata, error, device_info, sources = query_medical_api(question)
    
    # Add sources to response
    sources_html = format_sources(sources)
    full_response = response + sources_html if sources_html else response
    
    if error:
        return (
            f"<div style='color: #dc2626; padding: 15px; background: #fee2e2; border-radius: 8px; border-left: 4px solid #dc2626;'><strong>❌ Error:</strong> {error}</div>",
            metadata,
            device_info,
            ""
        )
    
    return full_response, metadata, device_info, json.dumps(sources)

# Create Gradio Interface with enhanced design
with gr.Blocks(
    title="Medical QA Assistant - GPU Optimized",
    css="""
    .chatbot-container { 
        height: 600px; 
        overflow-y: auto; 
        padding: 20px;
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.06);
    }
    
    .user-message {
        text-align: right;
        margin: 12px 0;
        animation: slideIn 0.3s ease-out;
    }
    
    .user-message-bubble {
        display: inline-block;
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        padding: 12px 16px;
        border-radius: 18px;
        max-width: 70%;
        word-wrap: break-word;
        box-shadow: 0 4px 6px rgba(99, 102, 241, 0.2);
        font-size: 14px;
    }
    
    .assistant-message {
        text-align: left;
        margin: 12px 0;
        animation: slideIn 0.3s ease-out;
    }
    
    .assistant-message-bubble {
        display: inline-block;
        background: white;
        color: #1f2937;
        padding: 12px 16px;
        border-radius: 18px;
        max-width: 70%;
        word-wrap: break-word;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 4px solid #6366f1;
        font-size: 14px;
    }
    
    @keyframes slideIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    """
) as demo:
    
    gr.HTML("""
    <div style='text-align: center; margin-bottom: 30px; background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%); padding: 30px; border-radius: 15px; box-shadow: 0 10px 30px rgba(99, 102, 241, 0.2);'>
        <h1 style='color: white; margin: 0; font-weight: 700; font-size: 36px;'>🏥 Medical Q&A Assistant</h1>
        <p style='color: rgba(255,255,255,0.9); font-size: 15px; margin: 10px 0 0 0;'>⚡ GPU-Optimized | Real-time Answers | Powered by TinyLlama + RAG</p>
    </div>
    """)
    
    with gr.Row():
        with gr.Column(scale=3):
            # Chat history display
            chat_display = gr.HTML(
                value="<div style='text-align: center; color: #9ca3af; padding: 40px; font-size: 14px;'>💬 Start a conversation by asking your medical question...</div>",
                elem_classes="chatbot-container"
            )
        
        with gr.Column(scale=1):
            gr.HTML("""
            <div style='background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%); padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);'>
                <h3 style='margin-top: 0; color: white; font-weight: 600;'>💡 Quick Tips</h3>
                <div style='font-size: 13px; color: white; line-height: 1.8;'>
                    <p>✅ Be specific in your question</p>
                    <p>✅ Ask about symptoms, treatments</p>
                    <p>✅ Ask for definitions</p>
                    <p>✅ Ask about prevention</p>
                </div>
                <hr style='border: none; border-top: 1px solid rgba(255,255,255,0.3); margin: 15px 0;'>
                <div style='background: rgba(0,0,0,0.2); padding: 12px; border-radius: 8px; font-size: 12px; color: white;'>
                    <strong>⚠️ Disclaimer:</strong> Educational info only. Always consult healthcare professionals.
                </div>
            </div>
            """)
    
    gr.HTML("<hr style='margin: 20px 0; border: none; border-top: 2px solid #e5e7eb;'>")
    
    # Input section
    with gr.Row():
        with gr.Column(scale=5):
            question_input = gr.Textbox(
                label="",
                placeholder="Ask your medical question... e.g., What is diabetes? How is hypertension treated?",
                lines=2,
                interactive=True,
                show_label=False,
                container=False
            )
        
        with gr.Column(scale=1):
            submit_btn = gr.Button(
                "🚀 Send",
                variant="primary",
                size="lg"
            )
    
    with gr.Row():
        with gr.Column(scale=1):
            clear_btn = gr.Button("🔄 New Chat", size="sm")
        with gr.Column(scale=4):
            pass
    
    gr.HTML("<hr style='margin: 20px 0; border: none; border-top: 1px solid #e5e7eb;'>")
    
    # Metadata section
    with gr.Row():
        with gr.Column(scale=2):
            metadata_output = gr.Markdown(
                value="*Response metrics will appear here...*",
            )
        
        with gr.Column(scale=1):
            device_output = gr.HTML(
                value="<div style='text-align: center; color: #6366f1; font-weight: 600; padding: 10px;'>🖥️ Device Info</div>",
            )
    
    # Store sources data
    sources_data = gr.State([])
    
    # Event handlers
    def submit_with_status(question, history_state):
        response, metadata, device_info, sources = process_question(question)
        
        # Create new history entry
        history_state = history_state or []
        
        # Add user message
        user_bubble = f"<div class='user-message'><div class='user-message-bubble'>{question}</div></div>"
        
        # Add assistant message
        assistant_bubble = f"<div class='assistant-message'><div class='assistant-message-bubble'>{response}</div></div>"
        
        history_state.append(user_bubble)
        history_state.append(assistant_bubble)
        
        # Create chat display HTML
        chat_html = "<div style='padding: 10px;'>" + "\n".join(history_state) + "</div>"
        
        return chat_html, metadata, device_info, sources
    
    def clear_chat():
        return (
            "<div style='text-align: center; color: #9ca3af; padding: 40px; font-size: 14px;'>💬 Start a conversation by asking your medical question...</div>",
            "*Response metrics will appear here...*",
            "<div style='text-align: center; color: #6366f1; font-weight: 600; padding: 10px;'>🖥️ Device Info</div>",
            []
        )
    
    # Create state for chat history
    history_state = gr.State([])
    
    submit_btn.click(
        fn=submit_with_status,
        inputs=[question_input, history_state],
        outputs=[chat_display, metadata_output, device_output, sources_data]
    ).then(
        fn=lambda: "",
        inputs=[],
        outputs=[question_input]
    )
    
    question_input.submit(
        fn=submit_with_status,
        inputs=[question_input, history_state],
        outputs=[chat_display, metadata_output, device_output, sources_data]
    ).then(
        fn=lambda: "",
        inputs=[],
        outputs=[question_input]
    )
    
    clear_btn.click(
        fn=clear_chat,
        outputs=[chat_display, metadata_output, device_output, sources_data]
    ).then(
        fn=lambda: [],
        inputs=[],
        outputs=[history_state]
    )

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 Starting Medical QA Assistant UI")
    print("="*50)
    
    # Get device info
    device_info = get_device_info()
    print(f"Backend Device: {device_info.get('device', 'Unknown')}")
    print(f"GPU Available: {device_info.get('gpu_available', False)}")
    
    try:
        # Try with theme for newer Gradio versions
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,
            show_error=True,
            theme=gr.themes.Soft(
                primary_hue="purple",
                secondary_hue="blue"
            )
        )
    except TypeError:
        # Fallback for older Gradio versions without theme support
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,
            show_error=True
        )

