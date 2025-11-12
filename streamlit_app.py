import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

from dimensionality_reduction_from_scratch import PCA, LDA, TSNE, UMAP


def load_sample_datasets():
    datasets = {}
    
    try:
        from sklearn.datasets import make_blobs, make_moons, make_circles, make_classification
        
        X_blobs, y_blobs = make_blobs(n_samples=300, centers=4, n_features=10, random_state=42, cluster_std=1.0)
        datasets['Blobs (10D)'] = {
            'data': pd.DataFrame(X_blobs, columns=[f'Feature {i+1}' for i in range(10)]),
            'target': y_blobs,
            'description': '10 features'
        }
        
        X_moons, y_moons = make_moons(n_samples=300, noise=0.1, random_state=42)
        datasets['Moons (2D)'] = {
            'data': pd.DataFrame(X_moons, columns=['Feature 1', 'Feature 2']),
            'target': y_moons,
            'description': '2 features'
        }
        
        X_class, y_class = make_classification(n_samples=300, n_features=20, n_redundant=10,
                                               n_informative=10, n_clusters_per_class=1,
                                               random_state=42)
        datasets['Classification (20D)'] = {
            'data': pd.DataFrame(X_class, columns=[f'Feature {i+1}' for i in range(20)]),
            'target': y_class,
            'description': '20 features'
        }
        
    except ImportError:
        pass
    
    try:
        from sklearn.datasets import load_iris, load_wine, load_breast_cancer
        
        iris = load_iris()
        datasets['Iris'] = {
            'data': pd.DataFrame(iris.data, columns=iris.feature_names),
            'target': iris.target,
            'description': '4 features'
        }
        
        wine = load_wine()
        datasets['Wine'] = {
            'data': pd.DataFrame(wine.data, columns=wine.feature_names),
            'target': wine.target,
            'description': '13 features'
        }
        
        cancer = load_breast_cancer()
        datasets['Breast Cancer'] = {
            'data': pd.DataFrame(cancer.data, columns=cancer.feature_names),
            'target': cancer.target,
            'description': '30 features'
        }
    except ImportError:
        pass
    
    return datasets


def create_1d_plot(X, y=None, title="Visualization", feature_name=None):
    """Create a 1D visualization using histogram/strip plot"""
    if X.shape[1] != 1:
        return None
    
    x_data = X[:, 0]
    
    if feature_name is None:
        feature_name = "Component 1"
    
    fig = go.Figure()
    
    if y is not None:
        # Create separate traces for each class
        unique_labels = np.unique(y)
        color_palette = px.colors.qualitative.Dark2
        if len(unique_labels) > len(color_palette):
            color_palette = px.colors.qualitative.Set1
        
        for idx, label in enumerate(unique_labels):
            mask = y == label
            fig.add_trace(go.Histogram(
                x=x_data[mask],
                name=f'Class {label}',
                marker_color=color_palette[idx % len(color_palette)],
                opacity=0.7,
                nbinsx=30
            ))
        
        fig.update_layout(
            barmode='overlay',
            title=title,
            xaxis_title=feature_name,
            yaxis_title='Frequency',
            width=700,
            height=500,
            hovermode='closest'
        )
    else:
        # Single histogram if no labels
        fig.add_trace(go.Histogram(
            x=x_data,
            marker_color=px.colors.qualitative.Dark2[0],
            nbinsx=30
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title=feature_name,
            yaxis_title='Frequency',
            width=700,
            height=500,
            hovermode='closest'
        )
    
    return fig


def create_scatter_plot(X, y=None, title="Visualization", feature_names=None, colors=None):
    if feature_names is None:
        feature_names = [f'Component {i+1}' for i in range(X.shape[1])]
    
    if X.shape[1] < 2:
        return None
    
    x_data = X[:, 0]
    y_data = X[:, 1]
    
    if colors is None:
        if y is not None:
            unique_labels = np.unique(y)
            n_labels = len(unique_labels)
            color_palette = px.colors.qualitative.Dark2
            if n_labels > len(color_palette):
                color_palette = px.colors.qualitative.Set1
            if n_labels > len(color_palette):
                import matplotlib.cm as cm
                color_palette = []
                for i in range(n_labels):
                    rgba = cm.tab20(i % 20)
                    color_palette.append(f'rgb({int(rgba[0]*255)},{int(rgba[1]*255)},{int(rgba[2]*255)})')
            
            colors = [color_palette[int(np.where(unique_labels == label)[0]) % len(color_palette)] for label in y]
        else:
            colors = px.colors.qualitative.Dark2[0]
    
    fig = go.Figure()
    
    if y is not None:
        unique_labels = np.unique(y)
        for idx, label in enumerate(unique_labels):
            mask = y == label
            color_palette = px.colors.qualitative.Dark2
            if len(unique_labels) > len(color_palette):
                color_palette = px.colors.qualitative.Set1
            if len(unique_labels) > len(color_palette):
                import matplotlib.cm as cm
                color_palette = []
                for i in range(len(unique_labels)):
                    rgba = cm.tab20(i % 20)
                    color_palette.append(f'rgb({int(rgba[0]*255)},{int(rgba[1]*255)},{int(rgba[2]*255)})')
            
            fig.add_trace(go.Scatter(
                x=x_data[mask],
                y=y_data[mask],
                mode='markers',
                name=f'Class {label}',
                marker=dict(
                    size=12,
                    color=color_palette[idx % len(color_palette)],
                    line=dict(width=1, color='white')
                )
            ))
    else:
        fig.add_trace(go.Scatter(
            x=x_data,
            y=y_data,
            mode='markers',
            marker=dict(
                size=12,
                color=colors,
                line=dict(width=1, color='white')
            )
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title=feature_names[0],
        yaxis_title=feature_names[1],
        width=700,
        height=500,
        hovermode='closest'
    )
    
    return fig


def create_3d_scatter_plot(X, y=None, title="3D Visualization", feature_names=None):
    if feature_names is None:
        feature_names = [f'Component {i+1}' for i in range(X.shape[1])]
    
    if X.shape[1] < 3:
        return None
    
    x_data = X[:, 0]
    y_data = X[:, 1]
    z_data = X[:, 2]
    
    fig = go.Figure()
    
    if y is not None:
        unique_labels = np.unique(y)
        color_palette = px.colors.qualitative.Dark2
        if len(unique_labels) > len(color_palette):
            color_palette = px.colors.qualitative.Set1
        
        for idx, label in enumerate(unique_labels):
            mask = y == label
            fig.add_trace(go.Scatter3d(
                x=x_data[mask],
                y=y_data[mask],
                z=z_data[mask],
                mode='markers',
                name=f'Class {label}',
                marker=dict(
                    size=8,
                    color=color_palette[idx % len(color_palette)],
                    line=dict(width=1, color='white')
                )
            ))
    else:
        fig.add_trace(go.Scatter3d(
            x=x_data,
            y=y_data,
            z=z_data,
            mode='markers',
            marker=dict(
                size=8,
                color=px.colors.qualitative.Dark2[0]
            )
        ))
    
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title=feature_names[0],
            yaxis_title=feature_names[1],
            zaxis_title=feature_names[2]
        ),
        width=700,
        height=500
    )
    
    return fig


def main():
    st.set_page_config(
        page_title="Dimensionality Reduction from Scratch",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("Dimensionality Reduction Algorithms from Scratch")
    
    st.sidebar.header("Data Selection")
    
    data_source = st.sidebar.radio(
        "Choose data source:",
        ["Built-in Datasets", "Upload CSV"]
    )
    
    df = None
    df_labels = None
    dataset_name = ""
    
    if data_source == "Built-in Datasets":
        datasets = load_sample_datasets()
        
        if not datasets:
            st.error("No built-in datasets available. Please install scikit-learn.")
            return
        
        dataset_choice = st.sidebar.selectbox(
            "Select dataset:",
            list(datasets.keys())
        )
        
        if dataset_choice:
            dataset = datasets[dataset_choice]
            df = dataset['data']
            df_labels = dataset['target']
            dataset_name = dataset_choice
            
            st.sidebar.info(f"**{dataset_choice}**\n\n{dataset['description']}")
    
    elif data_source == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                dataset_name = uploaded_file.name
                
                if len(df.columns) < 2:
                    st.sidebar.error("Dataset must have at least 2 columns")
                    df = None
                else:
                    st.sidebar.success(f"Loaded {df.shape[0]} samples with {df.shape[1]} features")
            except Exception as e:
                st.sidebar.error(f"Error reading CSV: {str(e)}")
                df = None
    
    if df is not None:
        st.header(f"Dataset: {dataset_name}")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Samples", df.shape[0])
        with col2:
            st.metric("Features", df.shape[1])
        
        with st.expander("Dataset Preview"):
            st.dataframe(df.head(10))
        
        st.subheader("Model Configuration")
        
        feature_selection = st.multiselect(
            "Select features:",
            list(df.columns),
            default=[]
        )
        
        if len(feature_selection) == 0:
            feature_selection = list(df.columns)
        
        non_numeric_cols = df[feature_selection].select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric_cols:
            st.error(f"Non-numeric features: {', '.join(non_numeric_cols)}")
            st.error("Please encode categorical variables or remove them.")
            st.stop()
        
        if df[feature_selection].isnull().any().any():
            st.warning("Removing rows with missing values...")
            mask = ~df[feature_selection].isnull().any(axis=1)
            df = df[mask]
            if df_labels is not None:
                df_labels = df_labels[mask]
            st.info(f"Reduced to {len(df)} samples")
        
        if np.isinf(df[feature_selection].values).any():
            st.error("Infinite values detected")
            st.stop()
        
        if len(df) < 5:
            st.error("Not enough samples (minimum 5)")
            st.stop()
        
        X = df[feature_selection].values
        feature_names = feature_selection
        
        scale_features = st.checkbox(
            "Scale features",
            value=True
        )
        
        if scale_features:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
            st.session_state['scaler'] = scaler
        
        algorithm = st.selectbox(
            "Select Dimensionality Reduction Algorithm:",
            ["PCA", "t-SNE", "UMAP", "LDA"]
        )
        
        if algorithm == "PCA":
            st.markdown("#### PCA Parameters")
            n_components = st.slider(
                "Number of Components",
                2, min(10, X.shape[1], X.shape[0] - 1), 2, 1
            )
        
        elif algorithm == "t-SNE":
            st.markdown("#### t-SNE Parameters")
            col1, col2 = st.columns(2)
            with col1:
                n_components = st.slider(
                    "Number of Components",
                    2, 3, 2, 1
                )
            with col2:
                perplexity = st.slider(
                    "Perplexity",
                    5.0, 50.0, 30.0, 1.0
                )
            max_iters = st.slider(
                "Max Iterations",
                100, 2000, 1000, 100
            )
        
        elif algorithm == "UMAP":
            st.markdown("#### UMAP Parameters")
            col1, col2 = st.columns(2)
            with col1:
                n_components = st.slider(
                    "Number of Components",
                    2, 3, 2, 1
                )
            with col2:
                n_neighbors = st.slider(
                    "Number of Neighbors",
                    2, 50, 15, 1
                )
            min_dist = st.slider(
                "Min Distance",
                0.01, 1.0, 0.1, 0.01
            )
        
        elif algorithm == "LDA":
            st.markdown("#### LDA Parameters")
            if df_labels is None:
                st.error("LDA requires class labels. Please use a dataset with labels or upload a CSV with a target column.")
                st.stop()
            
            n_components = st.slider(
                "Number of Components",
                1, min(10, len(np.unique(df_labels)) - 1, X.shape[1]), 2, 1
            )
        
        if st.button("Run Dimensionality Reduction", type="primary"):
            with st.spinner(f"Running {algorithm}..."):
                try:
                    if algorithm == "PCA":
                        model = PCA(n_components=n_components)
                        X_transformed = model.fit_transform(X)
                        st.session_state['model'] = model
                        st.session_state['explained_variance'] = model.explained_variance_ratio_
                    
                    elif algorithm == "t-SNE":
                        model = TSNE(n_components=n_components, perplexity=perplexity, max_iters=max_iters)
                        X_transformed = model.fit_transform(X)
                        st.session_state['model'] = model
                    
                    elif algorithm == "UMAP":
                        model = UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist)
                        X_transformed = model.fit_transform(X)
                        st.session_state['model'] = model
                    
                    elif algorithm == "LDA":
                        model = LDA(n_components=n_components)
                        X_transformed = model.fit_transform(X, df_labels)
                        st.session_state['model'] = model
                        st.session_state['explained_variance'] = model.explained_variance_ratio_
                    
                    st.session_state['X'] = X
                    st.session_state['X_transformed'] = X_transformed
                    st.session_state['feature_names'] = feature_names
                    st.session_state['algorithm'] = algorithm
                    st.session_state['df_labels'] = df_labels
                    
                    st.success("Dimensionality reduction completed successfully!")
                    
                except Exception as e:
                    st.error(f"Error: {str(e)}")
                    import traceback
                    with st.expander("Error details"):
                        st.code(traceback.format_exc())
        
        if 'model' in st.session_state:
            X = st.session_state['X']
            X_transformed = st.session_state['X_transformed']
            feature_names = st.session_state['feature_names']
            algorithm = st.session_state['algorithm']
            df_labels = st.session_state.get('df_labels', None)
            
            st.header("Results")
            
            if algorithm in ["PCA", "LDA"] and 'explained_variance' in st.session_state:
                explained_var = st.session_state['explained_variance']
                st.subheader("Explained Variance")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Explained Variance", f"{np.sum(explained_var)*100:.2f}%")
                with col2:
                    st.metric("Number of Components", len(explained_var))
                
                fig_var = go.Figure(data=[
                    go.Bar(
                        x=[f'Component {i+1}' for i in range(len(explained_var))],
                        y=explained_var * 100,
                        marker_color='lightblue',
                        text=[f'{v*100:.2f}%' for v in explained_var],
                        textposition='auto'
                    )
                ])
                fig_var.update_layout(
                    title='Explained Variance by Component',
                    xaxis_title='Component',
                    yaxis_title='Explained Variance (%)',
                    height=400
                )
                st.plotly_chart(fig_var, use_container_width=True)
            
            st.markdown("---")
            st.subheader("Visualizations")
            
            if X.shape[1] == 2:
                st.markdown("#### Original Data (2D)")
                fig_original = create_scatter_plot(X, df_labels, "Original Data", feature_names)
                if fig_original:
                    st.plotly_chart(fig_original, use_container_width=True)
            elif X.shape[1] == 3:
                st.markdown("#### Original Data (3D)")
                fig_original = create_3d_scatter_plot(X, df_labels, "Original Data", feature_names)
                if fig_original:
                    st.plotly_chart(fig_original, use_container_width=True)
            else:
                st.markdown("#### Original Data Preview")
                st.info(f"Original data has {X.shape[1]} dimensions. Showing first 2 features.")
                fig_original = create_scatter_plot(X[:, :2], df_labels, "First 2 Features", feature_names[:2])
                if fig_original:
                    st.plotly_chart(fig_original, use_container_width=True)
            
            if X_transformed.shape[1] <= 3:
                st.markdown("#### Transformed Data")
                
                if X_transformed.shape[1] == 1:
                    component_name = f'{algorithm} Component 1'
                    fig_transformed = create_1d_plot(X_transformed, df_labels, f"{algorithm} Transformation", component_name)
                    if fig_transformed:
                        st.plotly_chart(fig_transformed, use_container_width=True)
                elif X_transformed.shape[1] == 2:
                    component_names = [f'{algorithm} Component 1', f'{algorithm} Component 2']
                    fig_transformed = create_scatter_plot(X_transformed, df_labels, f"{algorithm} Transformation", component_names)
                    if fig_transformed:
                        st.plotly_chart(fig_transformed, use_container_width=True)
                elif X_transformed.shape[1] == 3:
                    component_names = [f'{algorithm} Component 1', f'{algorithm} Component 2', f'{algorithm} Component 3']
                    fig_transformed = create_3d_scatter_plot(X_transformed, df_labels, f"{algorithm} Transformation", component_names)
                    if fig_transformed:
                        st.plotly_chart(fig_transformed, use_container_width=True)
            
            if X.shape[1] > 2 and X_transformed.shape[1] == 2:
                st.markdown("#### Comparison")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Original (First 2 Features)**")
                    fig_comp1 = create_scatter_plot(X[:, :2], df_labels, "", feature_names[:2])
                    if fig_comp1:
                        st.plotly_chart(fig_comp1, use_container_width=True)
                with col2:
                    st.markdown(f"**{algorithm} Transformation**")
                    component_names = [f'{algorithm} Component 1', f'{algorithm} Component 2']
                    fig_comp2 = create_scatter_plot(X_transformed, df_labels, "", component_names)
                    if fig_comp2:
                        st.plotly_chart(fig_comp2, use_container_width=True)
    
    else:
        st.info("Please select a data source from the sidebar to get started!")


if __name__ == "__main__":
    main()

