import streamlit as st
import pandas as pd


def sidebar_config():
    """
    Build sidebar configuration panel for model/grid selection.
    """
    st.sidebar.title("⚙️ Configuration")

    grid_option = st.sidebar.selectbox(
        "Choose Grid Size",
        ["36x19", "67x37", "130x73"],
        index=2
    )

    grid_to_model = {
        "36x19": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_36x19",
        "67x37": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_67x37",
        "130x73": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_130x73"
    }

    model_path = grid_to_model[grid_option]
    year = st.sidebar.number_input("Simulation Year", min_value=1, max_value=100, value=1)

    return model_path, grid_option, year


def display_results_table(results):
    """
    Display ranked results from optimization or prediction.
    """
    if results:
        df = pd.DataFrame(results)
        st.subheader("📊 Ranked Results")
        st.dataframe(df)
    else:
        st.info("No results to display yet.")


def ai_question_box(results):
    """
    Small question-answer box for simple chat queries about temperature results.
    """
    st.subheader("🤖 Ask your geothermal assistant")
    question = st.text_input("Ask (e.g., 'best site', 'average temperature', 'lowest temperature')")

    if question:
        q = question.lower()
        if "best" in q:
            st.success(f"🏆 Best site: {results[0]['site']} with {results[0]['average_temperature']:.2f} °C")
        elif "average" in q:
            st.info("\n".join([f"{r['site']}: {r['average_temperature']:.2f} °C" for r in results]))
        elif "lowest" in q or "worst" in q:
            st.warning(f"Lowest site: {results[-1]['site']} with {results[-1]['average_temperature']:.2f} °C")
        else:
            st.warning("Try asking: 'best site', 'average temp', or 'lowest temperature'")