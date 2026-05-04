import streamlit as st
import plotly.graph_objects as go

def create_fairness_graphs(baseline_results, mitigated_results):
    """
    Generates the Before & After comparison graphs for the dashboard.
    """
    col1, col2 = st.columns(2)

    with col1:
        st.write("**Fairness Metrics Comparison** (Closer to 0 or 1.0 is ideal)")
        fig_bar = go.Figure(data=[
            go.Bar(name='Baseline Model', x=['Statistical Parity', 'Equal Opportunity'], 
                   y=[baseline_results['stat_parity'], baseline_results['equal_opp']], marker_color='#EF553B'),
            go.Bar(name='Mitigated Model', x=['Statistical Parity', 'Equal Opportunity'], 
                   y=[mitigated_results['stat_parity'], mitigated_results['equal_opp']], marker_color='#00CC96')
        ])
        fig_bar.update_layout(barmode='group', margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

    with col2:
        st.write("**Accuracy vs. Fairness Landscape** (Moving up and right is the goal)")
        fig_scatter = go.Figure()
        
        # Baseline
        fig_scatter.add_trace(go.Scatter(
            x=[baseline_results['disp_impact']], y=[baseline_results['accuracy']], 
            mode='markers+text', name='Baseline', text=['Baseline'], textposition="bottom center",
            marker=dict(color='#EF553B', size=15)
        ))
        
        # Mitigated
        fig_scatter.add_trace(go.Scatter(
            x=[mitigated_results['disp_impact']], y=[mitigated_results['accuracy']], 
            mode='markers+text', name='Mitigated', text=['Mitigated'], textposition="top center",
            marker=dict(color='#00CC96', size=15)
        ))
        
        fig_scatter.add_shape(
            type="line", x0=baseline_results['disp_impact'], y0=baseline_results['accuracy'], 
            x1=mitigated_results['disp_impact'], y1=mitigated_results['accuracy'], 
            line=dict(color="gray", width=2, dash="dot")
        )
        
        fig_scatter.update_layout(
            xaxis_title="Fairness (Disparate Impact)", 
            yaxis_title="Accuracy Score",
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_scatter, use_container_width=True)