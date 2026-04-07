import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Interactive Linear Regression Learning", layout="wide")

# Custom CSS for better styling
st.markdown("""
<style>
.metric-container {
    background-color: #f0f2f6;
    padding: 10px;
    border-radius: 10px;
    margin: 5px 0;
}
.explanation-box {
    background-color: #e8f4fd;
    padding: 15px;
    border-radius: 10px;
    border-left: 4px solid #1f77b4;
    margin: 10px 0;
}
</style>
""", unsafe_allow_html=True)

st.title("Interactive Linear Regression Learning System")
st.markdown("Explore how linear regression learns, minimizes error, and converges to optimal solution")

# Initialize session state
if 'X' not in st.session_state:
    st.session_state.X = None
    st.session_state.y = None
    st.session_state.current_m = 1.0
    st.session_state.current_b = 0.0
    st.session_state.gradient_history = []
    st.session_state.loss_history = []

# Sidebar Controls
st.sidebar.header("Controls")

# Dataset Selection
st.sidebar.subheader("1. Dataset")
data_type = st.sidebar.radio("Choose Dataset:", ["Clean Linear", "Noisy", "With Outliers", "Custom"])

if data_type == "Clean Linear":
    np.random.seed(42)
    X = np.linspace(0, 10, 50)
    y = 2 * X + 1 + np.random.normal(0, 0.5, 50)
elif data_type == "Noisy":
    np.random.seed(42)
    X = np.linspace(0, 10, 50)
    y = 2 * X + 1 + np.random.normal(0, 2, 50)
elif data_type == "With Outliers":
    np.random.seed(42)
    X = np.linspace(0, 10, 50)
    y = 2 * X + 1 + np.random.normal(0, 0.5, 50)
    # Add outliers
    y[10] = 25
    y[40] = -5
else:  # Custom
    noise_level = st.sidebar.slider("Noise Level", 0.1, 3.0, 0.5)
    n_points = st.sidebar.slider("Number of Points", 20, 100, 50)
    np.random.seed(42)
    X = np.linspace(0, 10, n_points)
    y = 2 * X + 1 + np.random.normal(0, noise_level, n_points)

st.session_state.X = X
st.session_state.y = y

# Line Parameters
st.sidebar.subheader("2. Line Parameters")
manual_m = st.sidebar.slider("Slope (m)", -5.0, 5.0, st.session_state.current_m, 0.1)
manual_b = st.sidebar.slider("Intercept (b)", -10.0, 10.0, st.session_state.current_b, 0.1)

st.session_state.current_m = manual_m
st.session_state.current_b = manual_b

# Gradient Descent Settings
st.sidebar.subheader("3. Gradient Descent")
learning_rate = st.sidebar.slider("Learning Rate (alpha)", 0.001, 0.1, 0.01, 0.001)
n_iterations = st.sidebar.slider("Iterations", 10, 500, 100)

# Main Content - Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Data & Line Fit", 
    "2. Error Visualization", 
    "3. Loss Landscape", 
    "4. Gradient Descent", 
    "5. Learning Rate Experiments"
])

# Tab 1: Data & Line Fit
with tab1:
    st.header("Data Distribution & Line Fitting")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Create the main plot
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(X, y, alpha=0.7, color='blue', s=50, label='Data Points')
        
        # Plot current line
        x_line = np.linspace(X.min(), X.max(), 100)
        y_line = manual_m * x_line + manual_b
        ax.plot(x_line, y_line, color='red', linewidth=2, label=f'Current Line: y = {manual_m:.2f}x + {manual_b:.2f}')
        
        # Calculate and display MSE
        y_pred = manual_m * X + manual_b
        mse = mean_squared_error(y, y_pred)
        
        # Draw residuals
        for i in range(len(X)):
            ax.plot([X[i], X[i]], [y[i], y_pred[i]], 'g-', alpha=0.3, linewidth=1)
        
        ax.set_xlabel('X')
        ax.set_ylabel('y')
        ax.set_title(f'Linear Regression Fit (MSE: {mse:.4f})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        st.markdown('<div class="explanation-box">', unsafe_allow_html=True)
        st.markdown("**What's happening?**")
        st.markdown("- The red line tries to fit the blue data points")
        st.markdown("- Green lines show prediction errors (residuals)")
        st.markdown("- MSE measures average squared error")
        st.markdown(f"- **Current MSE: {mse:.4f}**")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("**Key Observation:**")
        st.markdown("Adjust the slope and intercept to minimize the green lines (errors).")

# Tab 2: Error Visualization
with tab2:
    st.header("Error / Loss Function (MSE)")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Residual plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Residuals plot
        y_pred = manual_m * X + manual_b
        residuals = y - y_pred
        
        ax1.scatter(y_pred, residuals, alpha=0.7, color='green')
        ax1.axhline(y=0, color='red', linestyle='--', linewidth=2)
        ax1.set_xlabel('Predicted Values')
        ax1.set_ylabel('Residuals')
        ax1.set_title('Residual Plot')
        ax1.grid(True, alpha=0.3)
        
        # Error distribution
        ax2.hist(residuals, bins=20, alpha=0.7, color='orange', edgecolor='black')
        ax2.set_xlabel('Residual Value')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Error Distribution')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.markdown('<div class="explanation-box">', unsafe_allow_html=True)
        st.markdown("**Understanding Errors:**")
        st.markdown("- Residuals = Actual - Predicted")
        st.markdown("- Good fit: residuals centered at 0")
        st.markdown("- MSE = Average of squared residuals")
        mse = mean_squared_error(y, manual_m * X + manual_b)
        st.markdown(f"- **Current MSE: {mse:.4f}**")
        st.markdown(f'- **RMSE: {np.sqrt(mse):.4f}**')
        st.markdown('</div>', unsafe_allow_html=True)

# Tab 3: Loss Landscape
with tab3:
    st.header("Loss Surface (Parameter Space)")
    
    # Create parameter grid
    m_range = np.linspace(-5, 5, 50)
    b_range = np.linspace(-10, 10, 50)
    M, B = np.meshgrid(m_range, b_range)
    
    # Calculate loss for each parameter combination
    loss_surface = np.zeros_like(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            y_pred = M[i, j] * X + B[i, j]
            loss_surface[i, j] = mean_squared_error(y, y_pred)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Create contour plot
        fig = go.Figure(data=go.Contour(
            x=m_range,
            y=b_range,
            z=loss_surface,
            colorscale='Viridis',
            contours_coloring='heatmap',
            contours=dict(
                showlabels=True,
                labelfont=dict(size=12, color='white')
            )
        ))
        
        # Add current point
        fig.add_trace(go.Scatter(
            x=[manual_m],
            y=[manual_b],
            mode='markers',
            marker=dict(size=15, color='red', symbol='x'),
            name='Current Parameters'
        ))
        
        fig.update_layout(
            title='Loss Surface (MSE)',
            xaxis_title='Slope (m)',
            yaxis_title='Intercept (b)',
            width=600,
            height=500
        )
        
        st.plotly_chart(fig)
    
    with col2:
        st.markdown('<div class="explanation-box">', unsafe_allow_html=True)
        st.markdown("**Loss Surface:**")
        st.markdown("- Each point represents (m, b) parameters")
        st.markdown("- Color shows MSE value")
        st.markdown("- Darker = Lower error")
        st.markdown("- Red X = Your current position")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("**What to observe:**")
        st.markdown("- Find the darkest spot (minimum)")
        st.markdown("- See how parameters affect error")

# Tab 4: Gradient Descent
with tab4:
    st.header("Gradient Descent Optimization")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if st.button("Run Gradient Descent"):
            # Initialize parameters
            m_gd = 0.0
            b_gd = 0.0
            st.session_state.gradient_history = [(m_gd, b_gd)]
            st.session_state.loss_history = []
            
            # Gradient descent
            n = len(X)
            for i in range(n_iterations):
                # Predictions
                y_pred = m_gd * X + b_gd
                
                # Calculate gradients
                dm = (-2/n) * np.sum(X * (y - y_pred))
                db = (-2/n) * np.sum(y - y_pred)
                
                # Update parameters
                m_gd -= learning_rate * dm
                b_gd -= learning_rate * db
                
                # Store history
                st.session_state.gradient_history.append((m_gd, b_gd))
                loss = mean_squared_error(y, y_pred)
                st.session_state.loss_history.append(loss)
        
        if st.session_state.gradient_history:
            # Plot gradient descent path
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Loss surface with path
            m_range = np.linspace(-5, 5, 50)
            b_range = np.linspace(-10, 10, 50)
            M, B = np.meshgrid(m_range, b_range)
            
            loss_surface = np.zeros_like(M)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    y_pred = M[i, j] * X + B[i, j]
                    loss_surface[i, j] = mean_squared_error(y, y_pred)
            
            # Contour plot
            contour = ax1.contour(M, B, loss_surface, levels=20, alpha=0.6)
            ax1.clabel(contour, inline=True, fontsize=8)
            
            # Plot gradient descent path
            history = st.session_state.gradient_history
            m_path = [point[0] for point in history]
            b_path = [point[1] for point in history]
            
            ax1.plot(m_path, b_path, 'r-o', markersize=3, linewidth=2, label='Gradient Descent Path')
            ax1.plot(m_path[0], b_path[0], 'go', markersize=8, label='Start')
            ax1.plot(m_path[-1], b_path[-1], 'ro', markersize=8, label='End')
            
            ax1.set_xlabel('Slope (m)')
            ax1.set_ylabel('Intercept (b)')
            ax1.set_title('Gradient Descent Path')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Loss vs iterations
            if st.session_state.loss_history:
                ax2.plot(st.session_state.loss_history, 'b-', linewidth=2)
                ax2.set_xlabel('Iteration')
                ax2.set_ylabel('MSE Loss')
                ax2.set_title('Loss vs Iterations')
                ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Show final results
            final_m, final_b = st.session_state.gradient_history[-1]
            final_loss = st.session_state.loss_history[-1]
            
            st.markdown(f"**Final Parameters:** m = {final_m:.4f}, b = {final_b:.4f}")
            st.markdown(f"**Final Loss:** {final_loss:.4f}")
    
    with col2:
        st.markdown('<div class="explanation-box">', unsafe_allow_html=True)
        st.markdown("**Gradient Descent:**")
        st.markdown("- Start: Random parameters")
        st.markdown("- Step: Follow gradient downhill")
        st.markdown("- Goal: Reach minimum loss")
        st.markdown(f"- **Learning Rate:** {learning_rate}")
        st.markdown(f"- **Iterations:** {n_iterations}")
        st.markdown('</div>', unsafe_allow_html=True)

# Tab 5: Learning Rate Experiments
with tab5:
    st.header("Learning Rate & Convergence Behavior")
    
    learning_rates = [0.001, 0.01, 0.05, 0.1]
    colors = ['blue', 'green', 'orange', 'red']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for lr, color in zip(learning_rates, colors):
        # Run gradient descent with different learning rates
        m_gd = 0.0
        b_gd = 0.0
        losses = []
        
        n = len(X)
        for i in range(200):  # Fixed iterations for comparison
            y_pred = m_gd * X + b_gd
            
            dm = (-2/n) * np.sum(X * (y - y_pred))
            db = (-2/n) * np.sum(y - y_pred)
            
            m_gd -= lr * dm
            b_gd -= lr * db
            
            loss = mean_squared_error(y, y_pred)
            losses.append(loss)
        
        ax.plot(losses, color=color, linewidth=2, label=f'LR = {lr}', alpha=0.8)
    
    ax.set_xlabel('Iteration')
    ax.set_ylabel('MSE Loss')
    ax.set_title('Learning Rate Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    st.pyplot(fig)
    
    st.markdown('<div class="explanation-box">', unsafe_allow_html=True)
    st.markdown("**Learning Rate Effects:**")
    st.markdown("- **Too small (0.001):** Slow convergence")
    st.markdown("- **Good (0.01):** Balanced convergence")
    st.markdown("- **Too large (0.05, 0.1):** May oscillate or diverge")
    st.markdown("**Key Insight:** Learning rate controls step size in parameter space")
    st.markdown('</div>', unsafe_allow_html=True)

# Footer with key takeaways
st.markdown("---")
st.markdown("## Key Takeaways")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Linear Regression:**")
    st.markdown("- Models linear relationships")
    st.markdown("- Minimizes squared error")
    st.markdown("- Sensitive to outliers")

with col2:
    st.markdown("**Gradient Descent:**")
    st.markdown("- Iterative optimization")
    st.markdown("- Learning rate is crucial")
    st.markdown("- Converges to minimum")

with col3:
    st.markdown("**Model Evaluation:**")
    st.markdown("- MSE measures fit quality")
    st.markdown("- Residuals show error patterns")
    st.markdown("- Loss surface guides optimization")