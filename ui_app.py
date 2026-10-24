import streamlit as st
import re
import time
import math
import random
from collections import defaultdict,Counter

import utils.transport
import utils.session
# ============================================================
#           PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="BBC Urdu News Generator",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
#           MODEL LOADING AND TRAINING (UPDATED)
# ============================================================

@st.cache_resource
def load_and_train_models():
    
    try:
        with open('cleaned.txt', "r", encoding="utf-8") as f:
            text = f.read()
            text = re.sub(r"\[\d+\]", "", text)
            text = text.strip()
    except FileNotFoundError:
        st.error("Error: cleaned.txt not found!")
        st.stop()

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    
    sentences = []
    for line in lines:
        if line.isdigit():
            continue
        tokens = line.split()
        if len(tokens) > 1:
            sentences.append(["[sos]"] + tokens + ["[eos]"])

    vocab = set()
    for s in sentences:
        vocab.update(s)
    V = len(vocab)

    return sentences, vocab, V


sentences, vocab, V = load_and_train_models()


# ============================================================
#           LANGUAGE MODEL CLASSES
# ============================================================

class UnigramModel:
    def __init__(self, sentences):
        self.unigram_counts = Counter()
        self.total_tokens = 0
        
        for sent in sentences:
            for word in sent:
                self.unigram_counts[word] += 1
                self.total_tokens += 1

    def probability(self, word, k=1):
        return (self.unigram_counts[word] + k) / (self.total_tokens + k * V)

    def generate_word(self, k=1):
        words = list(self.unigram_counts.keys())
        probs = [self.probability(w, k=k) for w in words]
        return random.choices(words, weights=probs)[0]


class BigramModel:
    def __init__(self, sentences):
        self.bigram_counts = defaultdict(Counter)
        self.unigram_counts = Counter()
        
        for sent in sentences:
            for i in range(len(sent)-1):
                w1, w2 = sent[i], sent[i+1]
                self.bigram_counts[w1][w2] += 1
                self.unigram_counts[w1] += 1

    def probability(self, w1, w2, k=1):
        return (self.bigram_counts[w1][w2] + k) / (self.unigram_counts[w1] + k * V)

    def generate_word(self, prev_word, k=1):
        candidates = self.bigram_counts[prev_word]
        
        if not candidates:
            return random.choice(list(vocab))
        
        words = list(candidates.keys())
        probs = [self.probability(prev_word, w, k=k) for w in words]
        return random.choices(words, weights=probs)[0]


class TrigramModel:
    def __init__(self, sentences, bigram_model, unigram_model):
        self.trigram_counts = defaultdict(Counter)
        self.context_counts = Counter()
        self.bigram_model = bigram_model
        self.unigram_model = unigram_model
        
        for sent in sentences:
            for i in range(len(sent)-2):
                w1, w2, w3 = sent[i], sent[i+1], sent[i+2]
                self.trigram_counts[(w1, w2)][w3] += 1
                self.context_counts[(w1, w2)] += 1

    def probability(self, w1, w2, w3, k=1):
        trigram_count = self.trigram_counts[(w1, w2)][w3]
        context_count = self.context_counts[(w1, w2)]
        
        if context_count == 0:
            return self.bigram_model.probability(w2, w3, k=k)
        
        return (trigram_count + k) / (context_count + k * V)

    def generate_word(self, w1, w2, k=1):
        candidates = self.trigram_counts[(w1, w2)]
        
        if candidates:
            words = list(candidates.keys())
            probs = [self.probability(w1, w2, w, k=k) for w in words]
            return random.choices(words, weights=probs)[0]
        
        # Backoff
        if w2 in self.bigram_model.bigram_counts:
            return self.bigram_model.generate_word(w2, k=k)
        
        return self.unigram_model.generate_word(k=k)


# Instantiate models
unigram_model = UnigramModel(sentences)
bigram_model = BigramModel(sentences)
trigram_model = TrigramModel(sentences, bigram_model, unigram_model)

total_tokens = sum(len(s) for s in sentences)


# ============================================================
#           GENERATION FUNCTIONS
# ============================================================
def generate_article(model_type="bigram", k = 1, seed=""):
    
    seed_tokens = seed.split()
    
    if len(seed_tokens) < 5 or len(seed_tokens) > 8:
        print("Seed must contain 5–8 Urdu words.")
        return
    
    article = seed_tokens.copy()
    sentence_count = 0
    
    while len(article) < 250:
        
        if model_type == "bigram":
            next_word = bigram_model.generate_word(article[-1], k = k)
        
        elif model_type == "trigram":
            if len(article) < 2:
                next_word = unigram_model.generate_word(k=k)
            else:
                next_word = trigram_model.generate_word(article[-2], article[-1], k=k)
        
        article.append(next_word)
        
        if next_word == "[eos]":
            sentence_count += 1
        
        if sentence_count >= 5 and len(article) >= 200:
            break
        
        if len(article) >= 300:
            break
    
    # Remove sentence tokens
    final_article = [w for w in article if w not in ["[sos]", "[eos]"]]
    
    return " ".join(final_article)



def generate_headline(model_type="bigram", k = 1, seed=""):
    
    seed_tokens = seed.split()
    headline = seed_tokens.copy()
    
    while len(headline) < 14:
        
        if model_type == "bigram":
            next_word = bigram_model.generate_word(headline[-1], k=k)
        
        else:  # trigram
            if len(headline) < 2:
                next_word = unigram_model.generate_word(k=k)
            else:
                next_word = trigram_model.generate_word(headline[-2], headline[-1], k=k)
        
        if next_word == "[eos]":
            break
        
        headline.append(next_word)
    
    final = [w for w in headline if w not in ["[sos]", "[eos]"]]
    return " ".join(final)


# ============================================================
#           STREAMING TEXT EFFECT
# ============================================================

def stream_text(text, placeholder, typing_speed=0.02):
    """Display text with typing effect like an LLM"""
    displayed_text = ""
    words = text.split()
    
    for i, word in enumerate(words):
        displayed_text += word + " "
        
        # Update display
        placeholder.markdown(
            f'<div class="urdu-text" dir="rtl">{displayed_text}▌</div>',
            unsafe_allow_html=True
        )
        
        # Typing delay
        time.sleep(typing_speed)
    
    # Final display without cursor
    placeholder.markdown(
        f'<div class="urdu-text" dir = "rtl">{displayed_text}</div>',
        unsafe_allow_html=True
    )

# ============================================================
#           STREAMLIT UI
# ============================================================

# Header
st.title("BBC Urdu News Article Generator")
st.markdown("### Statistical N-gram Language Model (Bigram & Trigram with Backoff)")

# Sidebar
with st.sidebar:
    st.header("Configuration")
    
    # Model Selection
    model_type = st.radio(
        "**Select Model:**",
        ["Bigram", "Trigram (with Backoff)"],
        help="Choose between Bigram or Trigram language model"
    )
    
    # Generation Type
    gen_type = st.radio(
        "**Generation Type:**",
        ["Article (Full Length)", "Headline (Short)"],
        help="Generate full article or short headline"
    )
    
    # Smoothing parameter
    k_value = st.slider(
        "**Smoothing (k):**",
        min_value=0.1,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="K smoothing parameter"
    )
    
    # Typing speed
    typing_speed = st.slider(
        "**Typing Speed:**",
        min_value=0.001,
        max_value=0.1,
        value=0.02,
        step=0.005,
        help="Speed of text streaming effect"
    )
    
    st.divider()
    
    # Statistics
    st.markdown("### Model Statistics")
    st.markdown(f"""
    <div class="stats-box">
    <b>Vocabulary:</b> {V:,} words<br>
    <b>Total Tokens:</b> {total_tokens:,}<br>
    </div>
    """, unsafe_allow_html=True)

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### Input Seed Prompt")
    
    # Seed input
    if gen_type == "Article (Full Length)":
        seed_input = st.text_input(
            "Enter Urdu seed (5-8 words):",
            value="پاکستان میں موسم کی تبدیلی",
            help="Enter 5-8 Urdu words to start the article"
        )
        min_words_req = 5
        max_words_req = 8
    else:
        seed_input = st.text_input(
            "Enter Urdu seed (2+ words):",
            value="پاکستان میں",
            help="Enter 2 or more Urdu words for headline"
        )
        min_words_req = 2
        max_words_req = 999

with col2:
    st.markdown("### Examples")
    st.markdown("""
    **Articles:**
    - پاکستان میں موسم کی تبدیلی
    - حکومت نے نئی پالیسی کا
    - کراچی میں بارش کے بعد
    
    **Headlines:**
    - پاکستان میں
    - حکومت نے
    - نیا قانون
    """)

# Generate button
st.markdown("---")
if st.button("Generate Text", use_container_width=True):
    
    # Validate seed
    seed_tokens = seed_input.strip().split()
    if len(seed_tokens) < min_words_req:
        st.error(f"Seed must contain at least {min_words_req} words!")
    elif gen_type == "Article (Full Length)" and len(seed_tokens) > max_words_req:
        st.error(f"Seed must contain at most {max_words_req} words!")
    else:
        # Generation info
        st.success(f"Generating with **{model_type}** model...")
        
        with st.spinner("Generating..."):
            # Generate text
            if gen_type == "Article (Full Length)":
                if model_type == "Bigram":
                    generated_text = generate_article(model_type = "bigram", seed = seed_input, k=k_value)
                else:
                    generated_text = generate_article(model_type = "trigram", seed = seed_input, k=k_value)
            else:
                if model_type == "Bigram":
                    generated_text = generate_headline(model_type = "bigram", seed = seed_input, k=k_value)
                else:
                    generated_text = generate_headline(model_type = "trigram", seed = seed_input, k=k_value)
        
        # Display with streaming effect
        st.markdown("### Generated Text:")
        placeholder = st.empty()
        
        if gen_type == "Headline (Short)":
            # For headlines, show with special styling
            time.sleep(0.5)
            placeholder.markdown(
                f'<div class="headline-text" dir="rtl>{generated_text}</div>',
                unsafe_allow_html=True
            )
        else:
            # For articles, stream the text
            stream_text(generated_text, placeholder, typing_speed)
        
        # Statistics
        word_count = len(generated_text.split())
        sentence_count = generated_text.count("۔") + generated_text.count("؟") + generated_text.count("!")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Words", word_count)
        with col2:
            st.metric("Sentences", sentence_count)
        with col3:
            st.metric("Model", model_type)
        
        # Download option
        st.download_button(
            label="Download Generated Text",
            data=generated_text,
            file_name="generated_urdu_text.txt",
            mime="text/plain"
        )

# ============================================================
#           DEMO SECTION
# ============================================================

st.markdown("---")
st.markdown("## Quick Demo")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Generate 3 Articles"):
        st.markdown("### Generated Articles")
        article_seeds = [
            "پاکستان میں موسم کی تبدیلی",
            "حکومت نے نئی پالیسی کا",
            "کراچی میں بارش کے بعد"
        ]
        
        for i, seed in enumerate(article_seeds, 1):
            with st.expander(f"Article {i}: {seed}"):
                with st.spinner("Generating..."):
                    if model_type == "Bigram":
                        article = generate_article(model_type = "bigram", seed = seed_input, k=k_value)
                    else:
                        article = generate_article(model_type = "trigram", seed = seed_input, k=k_value)
                
                st.markdown(
                    f'<div class="urdu-text">{article}</div>',
                    unsafe_allow_html=True
                )
                st.caption(f"Words: {len(article.split())}")

with col2:
    if st.button("Generate 5 Headlines"):
        st.markdown("### Generated Headlines")
        headline_seeds = [
            "پاکستان میں",
            "حکومت نے",
            "کراچی میں",
            "نیا قانون بنے",
            "وزیر اعظم نے"
        ]
        
        for i, seed in enumerate(headline_seeds, 1):
            with st.spinner("Generating..."):
                if model_type == "Bigram":
                    headline = generate_headline(model_type="bigram", k=k_value, seed=seed)
                else:
                    headline = generate_headline(model_type="trigram", k=k_value, seed=seed)
            
            st.markdown(
                f'<div class="headline-text">{i}. {headline}</div>',
                unsafe_allow_html=True
            )

with col3:
    if st.button("Compare Models"):
        st.markdown("### Model Comparison")
        test_seed = "پاکستان میں موسم کی"
        
        st.markdown("**Seed:** " + test_seed)
        
        with st.spinner("Generating with Bigram..."):
            article_bi = generate_headline(model_type="bigram", k=k_value, seed=test_seed)
        
        with st.spinner("Generating with Trigram..."):
            article_tri = generate_headline(model_type="trigram", k=k_value, seed=test_seed)
        
        st.markdown("**Bigram:**")
        st.markdown(
            f'<div class="urdu-text">{article_bi}</div>',
            unsafe_allow_html=True
        )
        
        st.markdown("**Trigram:**")
        st.markdown(
            f'<div class="urdu-text">{article_tri}</div>',
            unsafe_allow_html=True
        )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><b>BBC Urdu News Generator</b> | Built with Streamlit</p>
    <p>Statistical N-gram Language Model | Assignment Part 2</p>
</div>
""", unsafe_allow_html=True)
