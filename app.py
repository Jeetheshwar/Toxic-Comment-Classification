import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datasets import load_dataset


# Page config
st.set_page_config(
    page_title="Toxicity Checker",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
# Custom CSS
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');
    
    .main {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        font-family: 'Inter', sans-serif;
    }
    .stTextInput > div > div > input {
        background-color: #2a2a3c;
        color: white;
        border: 1px solid #4a4a5a;
        font-family: 'Inter', sans-serif;
    }
    .stTextArea > div > div > textarea {
        background-color: #2a2a3c;
        color: white;
        border: 1px solid #4a4a5a;
        font-size: 16px !important;
        font-family: 'Inter', sans-serif;
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(45deg, #0061ff 0%, #60efff 100%);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 25px;
        font-weight: 600;
        font-family: 'Poppins', sans-serif;
        letter-spacing: 0.8px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 97, 255, 0.2);
        text-transform: uppercase;
        margin: 10px 0;
    }
    /* ...existing hover and active states... */
    
    .toxicity-card {
        background: rgba(255,255,255,0.05);
        padding: 20px;
        border-radius: 15px;
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        border: 1px solid rgba(255, 255, 255, 0.1);
        height: fit-content;
        font-family: 'Inter', sans-serif;
    }
    h1, h2, h3 {
        color: white !important;
        margin-bottom: 1rem;
        font-family: 'Poppins', sans-serif;
        font-weight: 600;
    }
    p {
        color: #e0e0e0 !important;
        line-height: 1.6;
        font-family: 'Inter', sans-serif;
    }
    /* ...rest of the existing CSS... */
</style>
""", unsafe_allow_html=True)

def create_gauge_charts(predictions):
    fig = make_subplots(
        rows=3, cols=2,
        specs=[[{'type': 'indicator'}, {'type': 'indicator'}],
               [{'type': 'indicator'}, {'type': 'indicator'}],
               [{'type': 'indicator'}, {'type': 'indicator'}]],
        subplot_titles=tuple(label.replace('_', ' ').title() for label in predictions.keys()),
        vertical_spacing=0.12
    )

    colors = {
        'low': {
            'bar': '#00E676',
            'steps': ['rgba(0, 230, 118, 0.1)', 'rgba(0, 230, 118, 0.2)', 'rgba(0, 230, 118, 0.3)']
        },
        'medium': {
            'bar': '#FFB300',
            'steps': ['rgba(255, 179, 0, 0.1)', 'rgba(255, 179, 0, 0.2)', 'rgba(255, 179, 0, 0.3)']
        },
        'high': {
            'bar': '#FF1744',
            'steps': ['rgba(255, 23, 68, 0.1)', 'rgba(255, 23, 68, 0.2)', 'rgba(255, 23, 68, 0.3)']
        }
    }

    row = 1
    col = 1
    for label, value in predictions.items():
        value = value * 100
        if value < 33:
            color_set = colors['low']
        elif value < 66:
            color_set = colors['medium']
        else:
            color_set = colors['high']

        fig.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=value,
                title={
                    'text': "",
                    'font': {'color': 'white', 'size': 16, 'family': 'Arial'}
                },
                gauge={
                    'axis': {
                        'range': [0, 100],
                        'tickcolor': "white",
                        'tickwidth': 2,
                        'ticklen': 8,
                        'tickfont': {'size': 12, 'color': 'white'}
                    },
                    'bar': {
                        'color': color_set['bar'],
                        'thickness': 0.6
                    },
                    'bgcolor': 'rgba(0,0,0,0)',
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 33], 'color': color_set['steps'][0]},
                        {'range': [33, 66], 'color': color_set['steps'][1]},
                        {'range': [66, 100], 'color': color_set['steps'][2]}
                    ],
                    'threshold': {
                        'line': {'color': "white", 'width': 3},
                        'thickness': 0.8,
                        'value': value
                    }
                },
                number={
                    'font': {'color': 'white', 'size': 24, 'family': 'Arial'},
                    'suffix': '%',
                    'valueformat': '.1f'
                }
            ),
            row=row, col=col
        )

        col += 1
        if col > 2:
            col = 1
            row += 1

    fig.update_layout(
        height=800,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=80, b=20, l=20, r=20),
        showlegend=False,
        grid={'rows': 3, 'columns': 2, 'pattern': 'independent'},
        font={'color': 'white', 'family': 'Arial'}
    )

    # Update annotations to move titles up
    if fig.layout.annotations:
        for ann in fig.layout.annotations:
            ann['font'] = dict(color='white', size=18, family='Arial')
            ann['y'] = float(ann['y']) + 0.04  # Move titles up slightly

    return fig

def get_severity_color(value):
    if value < 0.33:
        return "green"
    elif value < 0.66:
        return "orange"
    else:
        return "red"

def main():
    # Load model
    @st.cache_resource
    def get_model():
        model_name = "unitary/toxic-bert"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        return model, tokenizer, device
    
    model, tokenizer, device = get_model()
    
    # Header
    st.title("🛡️ Comment Toxicity Checker")
    
    # Create two columns for layout
    left_col, right_col = st.columns([1, 1.2], gap="large")
    
    with left_col:
        st.markdown("""
        <div class="toxicity-card">
            <h3>About this Tool</h3>
            <p>
                This AI-powered tool analyzes comments for different types of toxicity using the Toxic-BERT model.
                It can detect various forms of toxic content including:
            </p>
            <ul style="color: #e0e0e0;">
                <li>General Toxicity</li>
                <li>Severe Toxicity</li>
                <li>Obscene Content</li>
                <li>Threats</li>
                <li>Insults</li>
                <li>Identity-based Hate</li>
            </ul>
            <p>Enter your text below to check its toxicity levels.</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Text input
        text = st.text_area("Enter your comment:", height=150, placeholder="Type or paste your comment here...")
        analyze_button = st.button("🔍 Analyze Comment")
    
    with right_col:
        if analyze_button:
            if text.strip():
                with st.spinner("🤖 Analyzing comment..."):
                    # Tokenize and predict
                    inputs = tokenizer(
                        text,
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt"
                    ).to(device)
                    
                    with torch.no_grad():
                        outputs = model(**inputs)
                        predictions = torch.sigmoid(outputs.logits)[0].cpu().numpy()
                    
                    # Create predictions dictionary
                    pred_dict = {
                        'toxic': float(predictions[0]),
                        'severe_toxic': float(predictions[1]),
                        'obscene': float(predictions[2]),
                        'threat': float(predictions[3]),
                        'insult': float(predictions[4]),
                        'identity_hate': float(predictions[5])
                    }
                    
                    # Display results
                    st.markdown("### Analysis Results")
                    
                    # Display gauge charts
                    fig = create_gauge_charts(pred_dict)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Overall assessment
                    max_toxicity = max(pred_dict.values())
                    max_category = max(pred_dict.items(), key=lambda x: x[1])[0]
                    
                    severity_color = get_severity_color(max_toxicity)
                    
                    assessment = ""
                    if max_toxicity < 0.33:
                        assessment = "✅ This comment appears to be non-toxic and safe."
                    elif max_toxicity < 0.66:
                        assessment = f"⚠️ This comment shows moderate levels of {max_category.replace('_', ' ')}."
                    else:
                        assessment = f"🚫 This comment contains high levels of {max_category.replace('_', ' ')}!"
                    
                    st.markdown(f"""
                    <div class="toxicity-card">
                        <h3>Overall Assessment</h3>
                        <p style="font-size: 1.2em; color: {severity_color} !important;">
                            {assessment}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("Please enter some text to analyze.")
        else:
            # Placeholder content when no analysis is done
            st.markdown("""
            <div class="toxicity-card" style="height: 500px; display: flex; align-items: center; justify-content: center;">
                <div style="text-align: center;">
                    <h3 style="color: #8b8b8b !important;">Results will appear here</h3>
                    <p>Enter your comment and click Analyze to see the toxicity analysis</p>
                </div>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
