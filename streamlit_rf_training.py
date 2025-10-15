# 🌲 Random Forest GUI - Streamlit Version

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Page config
st.set_page_config(
    page_title="Random Forest Training",
    page_icon="🌲",
    layout="wide"
)

# Title
st.markdown("# 🌲 Random Forest GUI - Multi-output Support")
st.markdown("---")

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'y_pred' not in st.session_state:
    st.session_state.y_pred = None
if 'y_train_pred' not in st.session_state:
    st.session_state.y_train_pred = None
if 'y_val' not in st.session_state:
    st.session_state.y_val = None
if 'y_val_pred' not in st.session_state:
    st.session_state.y_val_pred = None
if 'X_val' not in st.session_state:
    st.session_state.X_val = None
if 'cv_scores' not in st.session_state:
    st.session_state.cv_scores = None
if 'clf' not in st.session_state:
    st.session_state.clf = None

# Step 1: Upload CSV
st.markdown("## 📂 Step 1: Upload CSV")
uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    try:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.success("✅ Data loaded successfully!")
        
        with st.expander("📊 Preview Data", expanded=True):
            st.dataframe(st.session_state.df.head())
            
        with st.expander("📈 Data Info"):
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Shape:**", st.session_state.df.shape)
                st.write("**Columns:**", list(st.session_state.df.columns))
            with col2:
                st.write("**Data Types:**")
                st.write(st.session_state.df.dtypes)
                
    except Exception as e:
        st.error(f"❌ Error loading file: {e}")

# Step 2: Feature and Target Selection
if st.session_state.df is not None:
    st.markdown("## 🎯 Step 2: Choose Features and Output(s)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**🧲 Select Features:**")
        features = st.multiselect(
            "Choose input features",
            options=st.session_state.df.columns.tolist(),
            default=[]
        )
    
    with col2:
        st.markdown("**🎯 Select Target(s):**")
        targets = st.multiselect(
            "Choose output column(s)",
            options=st.session_state.df.columns.tolist(),
            default=[]
        )

    # Step 3: Settings
    st.markdown("## ⚙️ Step 3: Settings")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        normalize = st.checkbox("🔄 Normalize [0,1]", value=False)
    
    with col2:
        train_ratio = st.slider("📊 Train Ratio", min_value=0.5, max_value=0.9, value=0.7, step=0.05)
    
    with col3:
        n_estimators = st.slider("🌲 Estimators", min_value=10, max_value=200, value=100, step=10)
    
    with col4:
        max_depth = st.slider("📏 Max Depth", min_value=1, max_value=20, value=5, step=1)

    # Step 4: Data Visualization
    st.markdown("## 📊 Step 4: Data Visualization")
    
    if st.button("📈 Visualize Data", type="secondary"):
        if st.session_state.df is not None:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**📊 Statistical Summary:**")
                st.dataframe(st.session_state.df.describe())
            
            with col2:
                # Correlation heatmap
                numeric_cols = st.session_state.df.select_dtypes(include=np.number)
                if numeric_cols.shape[1] > 1:
                    st.markdown("**🔥 Correlation Heatmap:**")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.heatmap(numeric_cols.corr(), annot=True, cmap="coolwarm", ax=ax)
                    ax.set_title("Correlation Heatmap")
                    st.pyplot(fig)
                    plt.close()

    # Step 5: Train Model
    st.markdown("## 🚀 Step 5: Train & Evaluate Model")
    
    if st.button("✅ Train Model", type="primary"):
        if not features:
            st.error("❌ Please select at least one feature.")
        elif not targets:
            st.error("❌ Please select at least one target.")
        else:
            try:
                with st.spinner("🔄 Training model..."):
                    # Prepare data
                    X = st.session_state.df[features]
                    if normalize:
                        scaler = MinMaxScaler()
                        X = scaler.fit_transform(X)
                    else:
                        X = X.values

                    if len(targets) == 1:
                        y = st.session_state.df[targets[0]]
                    else:
                        y = st.session_state.df[targets]

                    # Split data into train, validation, and test sets
                    X_temp, st.session_state.X_test, y_temp, st.session_state.y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42, stratify=y if len(targets) == 1 else None
                    )
                    st.session_state.X_train, st.session_state.X_val, st.session_state.y_train, st.session_state.y_val = train_test_split(
                        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp if len(targets) == 1 else None
                    )

                    # Train model
                    base_rf = RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        random_state=42
                    )
                    
                    if len(targets) > 1:
                        st.session_state.clf = MultiOutputClassifier(base_rf)
                    else:
                        st.session_state.clf = base_rf

                    # Fit model and get predictions for all sets
                    st.session_state.clf.fit(st.session_state.X_train, st.session_state.y_train)
                    st.session_state.y_pred = st.session_state.clf.predict(st.session_state.X_test)
                    st.session_state.y_train_pred = st.session_state.clf.predict(st.session_state.X_train)
                    st.session_state.y_val_pred = st.session_state.clf.predict(st.session_state.X_val)
                    
                    # Cross-validation scores
                    if len(targets) == 1:
                        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                        st.session_state.cv_scores = cross_val_score(st.session_state.clf, X_temp, y_temp, cv=cv, scoring='accuracy')
                    else:
                        # For multi-output, use regular k-fold
                        st.session_state.cv_scores = cross_val_score(st.session_state.clf, X_temp, y_temp, cv=5, scoring='accuracy')
                    
                    st.session_state.model_trained = True

                st.success("🎯 Model trained successfully!")
                
                # Show basic evaluation with validation
                if len(targets) == 1:
                    test_acc = accuracy_score(st.session_state.y_test, st.session_state.y_pred)
                    train_acc = accuracy_score(st.session_state.y_train, st.session_state.y_train_pred)
                    val_acc = accuracy_score(st.session_state.y_val, st.session_state.y_val_pred)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("🎯 Test Accuracy", f"{test_acc:.4f}")
                    with col2:
                        st.metric("📈 Train Accuracy", f"{train_acc:.4f}")
                    with col3:
                        st.metric("✅ Validation Accuracy", f"{val_acc:.4f}")
                        
                    # Cross-validation summary
                    if hasattr(st.session_state, 'cv_scores'):
                        st.info(f"🔄 Cross-Validation: {st.session_state.cv_scores.mean():.4f} ± {st.session_state.cv_scores.std():.4f}")
                else:
                    st.write("**Multi-output Results:**")
                    for idx, target in enumerate(targets):
                        test_acc = accuracy_score(st.session_state.y_test.iloc[:, idx], st.session_state.y_pred[:, idx])
                        train_acc = accuracy_score(st.session_state.y_train.iloc[:, idx], st.session_state.y_train_pred[:, idx])
                        val_acc = accuracy_score(st.session_state.y_val.iloc[:, idx], st.session_state.y_val_pred[:, idx])
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric(f"🎯 {target} - Test Acc", f"{test_acc:.4f}")
                        with col2:
                            st.metric(f"📈 {target} - Train Acc", f"{train_acc:.4f}")
                        with col3:
                            st.metric(f"✅ {target} - Val Acc", f"{val_acc:.4f}")

            except Exception as e:
                st.error(f"❌ Error training model: {e}")

    # Step 6: Performance Analysis
    if st.session_state.model_trained and features and targets:
        st.markdown("## 📈 Step 6: Performance Analysis")
        
        analysis_col1, analysis_col2, analysis_col3 = st.columns(3)
        
        with analysis_col1:
            if st.button("🌲 Estimators vs Performance", type="secondary"):
                with st.spinner("🔄 Analyzing estimators..."):
                    estimator_range = range(10, 201, 20)
                    train_scores = []
                    test_scores = []
                    
                    for n_est in estimator_range:
                        # Create model with current estimator count
                        base_rf = RandomForestClassifier(n_estimators=n_est, max_depth=max_depth, random_state=42)
                        if len(targets) > 1:
                            temp_clf = MultiOutputClassifier(base_rf)
                        else:
                            temp_clf = base_rf
                        
                        # Train and evaluate
                        temp_clf.fit(st.session_state.X_train, st.session_state.y_train)
                        train_pred = temp_clf.predict(st.session_state.X_train)
                        test_pred = temp_clf.predict(st.session_state.X_test)
                        
                        if len(targets) == 1:
                            train_acc = accuracy_score(st.session_state.y_train, train_pred)
                            test_acc = accuracy_score(st.session_state.y_test, test_pred)
                        else:
                            # Average accuracy across all targets
                            train_acc = np.mean([accuracy_score(st.session_state.y_train.iloc[:, idx], train_pred[:, idx]) 
                                               for idx in range(len(targets))])
                            test_acc = np.mean([accuracy_score(st.session_state.y_test.iloc[:, idx], test_pred[:, idx]) 
                                              for idx in range(len(targets))])
                        
                        train_scores.append(train_acc)
                        test_scores.append(test_acc)
                    
                    # Plot results
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.plot(estimator_range, train_scores, 'o-', label='Training Accuracy', color='green', linewidth=2)
                    ax.plot(estimator_range, test_scores, 's-', label='Test Accuracy', color='orange', linewidth=2)
                    ax.set_xlabel('Number of Estimators')
                    ax.set_ylabel('Accuracy')
                    ax.set_title('🌲 Number of Estimators vs Performance')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    ax.set_ylim([0, 1.05])
                    st.pyplot(fig)
                    plt.close()
                    
                    # Show best result
                    best_idx = np.argmax(test_scores)
                    st.success(f"🎯 Best Test Accuracy: {test_scores[best_idx]:.4f} with {list(estimator_range)[best_idx]} estimators")

        with analysis_col2:
            if st.button("📏 Max Depth vs Performance", type="secondary"):
                with st.spinner("🔄 Analyzing max depth..."):
                    depth_range = range(1, 21)
                    train_scores = []
                    test_scores = []
                    
                    for depth in depth_range:
                        # Create model with current max depth
                        base_rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=depth, random_state=42)
                        if len(targets) > 1:
                            temp_clf = MultiOutputClassifier(base_rf)
                        else:
                            temp_clf = base_rf
                        
                        # Train and evaluate
                        temp_clf.fit(st.session_state.X_train, st.session_state.y_train)
                        train_pred = temp_clf.predict(st.session_state.X_train)
                        test_pred = temp_clf.predict(st.session_state.X_test)
                        
                        if len(targets) == 1:
                            train_acc = accuracy_score(st.session_state.y_train, train_pred)
                            test_acc = accuracy_score(st.session_state.y_test, test_pred)
                        else:
                            # Average accuracy across all targets
                            train_acc = np.mean([accuracy_score(st.session_state.y_train.iloc[:, idx], train_pred[:, idx]) 
                                               for idx in range(len(targets))])
                            test_acc = np.mean([accuracy_score(st.session_state.y_test.iloc[:, idx], test_pred[:, idx]) 
                                              for idx in range(len(targets))])
                        
                        train_scores.append(train_acc)
                        test_scores.append(test_acc)
                    
                    # Plot results
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.plot(depth_range, train_scores, 'o-', label='Training Accuracy', color='blue', linewidth=2)
                    ax.plot(depth_range, test_scores, 's-', label='Test Accuracy', color='red', linewidth=2)
                    ax.set_xlabel('Max Depth')
                    ax.set_ylabel('Accuracy')
                    ax.set_title('📏 Max Depth vs Performance')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    ax.set_ylim([0, 1.05])
                    st.pyplot(fig)
                    plt.close()
                    
                    # Show best result
                    best_idx = np.argmax(test_scores)
                    st.success(f"🎯 Best Test Accuracy: {test_scores[best_idx]:.4f} with max depth {list(depth_range)[best_idx]}")

        with analysis_col3:
            if st.button("📊 Train Ratio vs Performance", type="secondary"):
                with st.spinner("🔄 Analyzing train/test ratios..."):
                    ratio_range = np.arange(0.5, 0.91, 0.05)
                    train_scores = []
                    test_scores = []
                    
                    # Prepare data once
                    X = st.session_state.df[features]
                    if normalize:
                        scaler = MinMaxScaler()
                        X = scaler.fit_transform(X)
                    else:
                        X = X.values

                    if len(targets) == 1:
                        y = st.session_state.df[targets[0]]
                    else:
                        y = st.session_state.df[targets]
                    
                    for ratio in ratio_range:
                        # Split data with current ratio
                        X_train_temp, X_test_temp, y_train_temp, y_test_temp = train_test_split(
                            X, y, train_size=ratio, random_state=42
                        )
                        
                        # Create and train model
                        base_rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
                        if len(targets) > 1:
                            temp_clf = MultiOutputClassifier(base_rf)
                        else:
                            temp_clf = base_rf
                        
                        temp_clf.fit(X_train_temp, y_train_temp)
                        train_pred = temp_clf.predict(X_train_temp)
                        test_pred = temp_clf.predict(X_test_temp)
                        
                        if len(targets) == 1:
                            train_acc = accuracy_score(y_train_temp, train_pred)
                            test_acc = accuracy_score(y_test_temp, test_pred)
                        else:
                            # Average accuracy across all targets
                            train_acc = np.mean([accuracy_score(y_train_temp.iloc[:, idx], train_pred[:, idx]) 
                                               for idx in range(len(targets))])
                            test_acc = np.mean([accuracy_score(y_test_temp.iloc[:, idx], test_pred[:, idx]) 
                                              for idx in range(len(targets))])
                        
                        train_scores.append(train_acc)
                        test_scores.append(test_acc)
                    
                    # Plot results
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.plot(ratio_range, train_scores, 'o-', label='Training Accuracy', color='purple', linewidth=2)
                    ax.plot(ratio_range, test_scores, 's-', label='Test Accuracy', color='brown', linewidth=2)
                    ax.set_xlabel('Training Ratio')
                    ax.set_ylabel('Accuracy')
                    ax.set_title('📊 Training Ratio vs Performance')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    ax.set_ylim([0, 1.05])
                    st.pyplot(fig)
                    plt.close()
                    
                    # Show best result
                    best_idx = np.argmax(test_scores)
                    st.success(f"🎯 Best Test Accuracy: {test_scores[best_idx]:.4f} with train ratio {ratio_range[best_idx]:.2f}")

    # Step 7: Model Evaluation
    if st.session_state.model_trained:
        st.markdown("## 📋 Step 7: Model Evaluation")
        
        eval_col1, eval_col2, eval_col3 = st.columns(3)
        
        with eval_col1:
            if st.button("📊 Show Training Evaluation", type="secondary"):
                st.markdown("### 📈 Training Performance")
                
                if len(targets) == 1:
                    # Single output evaluation
                    train_acc = accuracy_score(st.session_state.y_train, st.session_state.y_train_pred)
                    
                    st.markdown(f"**✅ Training Accuracy: {train_acc:.4f}**")
                    
                    # Classification report
                    report = classification_report(st.session_state.y_train, st.session_state.y_train_pred, output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Confusion matrix
                        st.markdown("**🔥 Training Confusion Matrix:**")
                        cm = confusion_matrix(st.session_state.y_train, st.session_state.y_train_pred)
                        fig, ax = plt.subplots(figsize=(6, 4))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax)
                        ax.set_title("Training Confusion Matrix")
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("Actual")
                        st.pyplot(fig)
                        plt.close()
                    
                    with col2:
                        # Metrics plot
                        st.markdown("**📈 Training Metrics:**")
                        metrics_df = pd.DataFrame(report).transpose().drop(['accuracy', 'macro avg', 'weighted avg'])
                        fig, ax = plt.subplots(figsize=(6, 4))
                        metrics_df[['precision', 'recall', 'f1-score']].plot(kind='bar', ax=ax)
                        ax.set_title("Training: Precision / Recall / F1-score")
                        ax.set_ylim(0, 1)
                        ax.grid(True)
                        plt.xticks(rotation=45)
                        st.pyplot(fig)
                        plt.close()
                        
                else:
                    # Multi-output evaluation
                    for idx, target in enumerate(targets):
                        st.markdown(f"#### � Output: {target}")
                        
                        train_acc = accuracy_score(st.session_state.y_train.iloc[:, idx], st.session_state.y_train_pred[:, idx])
                        st.markdown(f"**Accuracy: {train_acc:.4f}**")
                        
                        # Classification report
                        report = classification_report(st.session_state.y_train.iloc[:, idx], st.session_state.y_train_pred[:, idx], output_dict=True)
                        report_df = pd.DataFrame(report).transpose()
                        st.dataframe(report_df)
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Confusion matrix
                            cm = confusion_matrix(st.session_state.y_train.iloc[:, idx], st.session_state.y_train_pred[:, idx])
                            fig, ax = plt.subplots(figsize=(6, 4))
                            sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax)
                            ax.set_title(f"Training Confusion Matrix for {target}")
                            ax.set_xlabel("Predicted")
                            ax.set_ylabel("Actual")
                            st.pyplot(fig)
                            plt.close()
                        
                        with col2:
                            # Metrics plot
                            metrics_df = pd.DataFrame(report).transpose().drop(['accuracy', 'macro avg', 'weighted avg'])
                            fig, ax = plt.subplots(figsize=(6, 4))
                            metrics_df[['precision', 'recall', 'f1-score']].plot(kind='bar', ax=ax)
                            ax.set_title(f"Training: Precision / Recall / F1-score for {target}")
                            ax.set_ylim(0, 1)
                            ax.grid(True)
                            plt.xticks(rotation=45)
                            st.pyplot(fig)
                            plt.close()
        
        with eval_col2:
            if st.button("✅ Show Validation Evaluation", type="secondary"):
                st.markdown("### ✅ Validation Performance")
                
                if hasattr(st.session_state, 'y_val') and hasattr(st.session_state, 'y_val_pred'):
                    if len(targets) == 1:
                        # Single output validation evaluation
                        y_true = st.session_state.y_val
                        y_pred = st.session_state.y_val_pred
                        
                        # Accuracy
                        val_acc = accuracy_score(y_true, y_pred)
                        st.metric("🎯 Validation Accuracy", f"{val_acc:.4f}")
                        
                        # Classification Report
                        st.markdown("#### 📋 Classification Report")
                        report = classification_report(y_true, y_pred, output_dict=True)
                        report_df = pd.DataFrame(report).transpose()
                        st.dataframe(report_df.round(4))
                        
                        # Confusion Matrix
                        st.markdown("#### 🔄 Confusion Matrix")
                        cm = confusion_matrix(y_true, y_pred)
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                        ax.set_xlabel('Predicted')
                        ax.set_ylabel('True')
                        ax.set_title('Validation Confusion Matrix')
                        st.pyplot(fig)
                        plt.close()
                        
                        # Feature Importance for Validation
                        st.markdown("#### 🌟 Feature Importance (from trained model)")
                        importance_df = pd.DataFrame({
                            'Feature': features,
                            'Importance': st.session_state.clf.feature_importances_
                        }).sort_values('Importance', ascending=True)
                        
                        fig, ax = plt.subplots(figsize=(10, max(6, len(features) * 0.3)))
                        ax.barh(importance_df['Feature'], importance_df['Importance'])
                        ax.set_xlabel('Importance')
                        ax.set_title('Feature Importance')
                        ax.grid(True)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                    else:
                        # Multi-output validation evaluation
                        st.write("**Multi-output Validation Results:**")
                        for idx, target in enumerate(targets):
                            st.markdown(f"#### 🎯 Target: {target}")
                            
                            y_true = st.session_state.y_val.iloc[:, idx]
                            y_pred = st.session_state.y_val_pred[:, idx]
                            
                            # Accuracy
                            val_acc = accuracy_score(y_true, y_pred)
                            st.metric(f"Validation Accuracy - {target}", f"{val_acc:.4f}")
                            
                            # Confusion Matrix
                            cm = confusion_matrix(y_true, y_pred)
                            fig, ax = plt.subplots(figsize=(6, 5))
                            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                            ax.set_xlabel('Predicted')
                            ax.set_ylabel('True')
                            ax.set_title(f'Validation Confusion Matrix - {target}')
                            st.pyplot(fig)
                            plt.close()
                else:
                    st.warning("Validation data not available. Please retrain the model to generate validation predictions.")
        
        with eval_col3:
            if st.button("🎯 Show Test Evaluation", type="secondary"):
                st.markdown("### 🎯 Test Performance")
                
                if len(targets) == 1:
                    # Single output evaluation
                    test_acc = accuracy_score(st.session_state.y_test, st.session_state.y_pred)
                    
                    st.markdown(f"**✅ Test Accuracy: {test_acc:.4f}**")
                    
                    # Classification report
                    report = classification_report(st.session_state.y_test, st.session_state.y_pred, output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Confusion matrix
                        st.markdown("**🔥 Test Confusion Matrix:**")
                        cm = confusion_matrix(st.session_state.y_test, st.session_state.y_pred)
                        fig, ax = plt.subplots(figsize=(6, 4))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                        ax.set_title("Test Confusion Matrix")
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("Actual")
                        st.pyplot(fig)
                        plt.close()
                    
                    with col2:
                        # Metrics plot
                        st.markdown("**📈 Test Metrics:**")
                        metrics_df = pd.DataFrame(report).transpose().drop(['accuracy', 'macro avg', 'weighted avg'])
                        fig, ax = plt.subplots(figsize=(6, 4))
                        metrics_df[['precision', 'recall', 'f1-score']].plot(kind='bar', ax=ax)
                        ax.set_title("Test: Precision / Recall / F1-score")
                        ax.set_ylim(0, 1)
                        ax.grid(True)
                        plt.xticks(rotation=45)
                        st.pyplot(fig)
                        plt.close()
                        
                else:
                    # Multi-output evaluation
                    for idx, target in enumerate(targets):
                        st.markdown(f"#### 🔹 Output: {target}")
                        
                        test_acc = accuracy_score(st.session_state.y_test.iloc[:, idx], st.session_state.y_pred[:, idx])
                        st.markdown(f"**Accuracy: {test_acc:.4f}**")
                        
                        # Classification report
                        report = classification_report(st.session_state.y_test.iloc[:, idx], st.session_state.y_pred[:, idx], output_dict=True)
                        report_df = pd.DataFrame(report).transpose()
                        st.dataframe(report_df)
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Confusion matrix
                            cm = confusion_matrix(st.session_state.y_test.iloc[:, idx], st.session_state.y_pred[:, idx])
                            fig, ax = plt.subplots(figsize=(6, 4))
                            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                            ax.set_title(f"Test Confusion Matrix for {target}")
                            ax.set_xlabel("Predicted")
                            ax.set_ylabel("Actual")
                            st.pyplot(fig)
                            plt.close()
                        
                        with col2:
                            # Metrics plot
                            metrics_df = pd.DataFrame(report).transpose().drop(['accuracy', 'macro avg', 'weighted avg'])
                            fig, ax = plt.subplots(figsize=(6, 4))
                            metrics_df[['precision', 'recall', 'f1-score']].plot(kind='bar', ax=ax)
                            ax.set_title(f"Test: Precision / Recall / F1-score for {target}")
                            ax.set_ylim(0, 1)
                            ax.grid(True)
                            plt.xticks(rotation=45)
                            st.pyplot(fig)
                            plt.close()

    # Step 8: Best Parameters & Model Export
    if st.session_state.model_trained:
        st.markdown("## 🔧 Step 8: Best Parameters & Model Management")
        
        # Initialize session state for best parameters
        if 'best_params' not in st.session_state:
            st.session_state.best_params = {
                'n_estimators': 100,
                'max_depth': 5,
                'train_ratio': 0.7
            }
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🏆 Find Best Parameters")
            if st.button("🔍 Auto-Find Best Parameters", type="primary"):
                with st.spinner("🔄 Searching for optimal parameters..."):
                    # Prepare data
                    X = st.session_state.df[features]
                    if normalize:
                        scaler = MinMaxScaler()
                        X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
                    
                    if len(targets) == 1:
                        y = st.session_state.df[targets[0]]
                    else:
                        y = st.session_state.df[targets]
                    
                    # Parameter grid search
                    param_grid = {
                        'n_estimators': [50, 100, 150, 200],
                        'max_depth': [3, 5, 10, 15, None],
                        'train_ratio': [0.6, 0.7, 0.8]
                    }
                    
                    best_score = 0
                    best_combination = {}
                    
                    total_combinations = len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['train_ratio'])
                    progress_bar = st.progress(0)
                    current_combo = 0
                    
                    for n_est in param_grid['n_estimators']:
                        for max_d in param_grid['max_depth']:
                            for train_r in param_grid['train_ratio']:
                                current_combo += 1
                                progress_bar.progress(current_combo / total_combinations)
                                
                                # Split data
                                X_temp, X_test_temp, y_temp, y_test_temp = train_test_split(
                                    X, y, test_size=1-train_r, random_state=42,
                                    stratify=y if len(targets) == 1 else None
                                )
                                
                                # Train model
                                base_rf = RandomForestClassifier(
                                    n_estimators=n_est,
                                    max_depth=max_d,
                                    random_state=42
                                )
                                
                                if len(targets) > 1:
                                    clf_temp = MultiOutputClassifier(base_rf)
                                else:
                                    clf_temp = base_rf
                                
                                clf_temp.fit(X_temp, y_temp)
                                y_pred_temp = clf_temp.predict(X_test_temp)
                                
                                # Calculate score
                                if len(targets) == 1:
                                    score = accuracy_score(y_test_temp, y_pred_temp)
                                else:
                                    score = np.mean([accuracy_score(y_test_temp.iloc[:, idx], y_pred_temp[:, idx]) 
                                                   for idx in range(len(targets))])
                                
                                if score > best_score:
                                    best_score = score
                                    best_combination = {
                                        'n_estimators': n_est,
                                        'max_depth': max_d,
                                        'train_ratio': train_r,
                                        'score': score
                                    }
                    
                    progress_bar.empty()
                    st.session_state.best_params = best_combination
                    
                    st.success(f"🎯 Best Parameters Found!")
                    st.write(f"**Best Accuracy:** {best_combination['score']:.4f}")
                    st.write(f"**Estimators:** {best_combination['n_estimators']}")
                    st.write(f"**Max Depth:** {best_combination['max_depth']}")
                    st.write(f"**Train Ratio:** {best_combination['train_ratio']:.1f}")
        
        with col2:
            st.markdown("### 🚀 Train with Best Parameters")
            if st.button("🏆 Retrain with Best Params", type="secondary"):
                with st.spinner("🔄 Training with optimal parameters..."):
                    # Use best parameters
                    X = st.session_state.df[features]
                    if normalize:
                        scaler = MinMaxScaler()
                        X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
                    
                    if len(targets) == 1:
                        y = st.session_state.df[targets[0]]
                    else:
                        y = st.session_state.df[targets]
                    
                    # Split with best ratio
                    best_train_ratio = st.session_state.best_params.get('train_ratio', 0.7)
                    X_temp, st.session_state.X_test, y_temp, st.session_state.y_test = train_test_split(
                        X, y, test_size=1-best_train_ratio, random_state=42,
                        stratify=y if len(targets) == 1 else None
                    )
                    st.session_state.X_train, st.session_state.X_val, st.session_state.y_train, st.session_state.y_val = train_test_split(
                        X_temp, y_temp, test_size=0.25, random_state=42,
                        stratify=y_temp if len(targets) == 1 else None
                    )
                    
                    # Train with best parameters
                    base_rf = RandomForestClassifier(
                        n_estimators=st.session_state.best_params.get('n_estimators', 100),
                        max_depth=st.session_state.best_params.get('max_depth', 5),
                        random_state=42
                    )
                    
                    if len(targets) > 1:
                        st.session_state.clf = MultiOutputClassifier(base_rf)
                    else:
                        st.session_state.clf = base_rf
                    
                    st.session_state.clf.fit(st.session_state.X_train, st.session_state.y_train)
                    st.session_state.y_pred = st.session_state.clf.predict(st.session_state.X_test)
                    st.session_state.y_train_pred = st.session_state.clf.predict(st.session_state.X_train)
                    st.session_state.y_val_pred = st.session_state.clf.predict(st.session_state.X_val)
                    
                    # Cross-validation with best model
                    if len(targets) == 1:
                        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                        st.session_state.cv_scores = cross_val_score(st.session_state.clf, X_temp, y_temp, cv=cv, scoring='accuracy')
                    else:
                        st.session_state.cv_scores = cross_val_score(st.session_state.clf, X_temp, y_temp, cv=5, scoring='accuracy')
                    
                    st.success("🎯 Model retrained with best parameters!")
                    
                    # Show improved results
                    if len(targets) == 1:
                        test_acc = accuracy_score(st.session_state.y_test, st.session_state.y_pred)
                        val_acc = accuracy_score(st.session_state.y_val, st.session_state.y_val_pred)
                        st.metric("🏆 Optimized Test Accuracy", f"{test_acc:.4f}")
                        st.metric("✅ Optimized Validation Accuracy", f"{val_acc:.4f}")

    # Step 9: Test Unseen Data
    if st.session_state.model_trained and hasattr(st.session_state, 'clf') and st.session_state.clf is not None:
        st.markdown("## 🔮 Step 9: Test Unseen Data")
        
        st.markdown("Upload new data to test your trained model on completely unseen samples:")
        
        # Upload unseen data
        unseen_file = st.file_uploader("📁 Upload Unseen Data (CSV)", type="csv", key="unseen_data")
        
        if unseen_file is not None:
            try:
                unseen_df = pd.read_csv(unseen_file)
                st.success("✅ Unseen data loaded successfully!")
                
                with st.expander("📊 Preview Unseen Data", expanded=True):
                    st.dataframe(unseen_df.head())
                    st.write(f"**Shape:** {unseen_df.shape}")
                
                # Check if required features are present
                missing_features = [f for f in features if f not in unseen_df.columns]
                
                if missing_features:
                    st.error(f"❌ Missing required features: {missing_features}")
                    st.info("💡 Make sure your unseen data has the same features used for training")
                else:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if st.button("🔮 Predict on Unseen Data", type="primary"):
                            with st.spinner("🔄 Making predictions..."):
                                # Prepare unseen data
                                X_unseen = unseen_df[features]
                                
                                # Apply same normalization if used during training
                                if normalize:
                                    # Use the same scaler fitted on training data
                                    scaler = MinMaxScaler()
                                    # Fit on original training data features
                                    scaler.fit(st.session_state.df[features])
                                    X_unseen = pd.DataFrame(scaler.transform(X_unseen), columns=X_unseen.columns)
                                
                                # Make predictions
                                predictions = st.session_state.clf.predict(X_unseen)
                                
                                if len(targets) == 1:
                                    # Single output
                                    unseen_df['Predicted'] = predictions
                                    st.markdown("### 🎯 Predictions Results")
                                    st.dataframe(unseen_df)
                                    
                                    # Show prediction distribution
                                    st.markdown("### 📊 Prediction Distribution")
                                    pred_counts = pd.Series(predictions).value_counts()
                                    fig, ax = plt.subplots(figsize=(8, 5))
                                    pred_counts.plot(kind='bar', ax=ax)
                                    ax.set_title("Distribution of Predictions on Unseen Data")
                                    ax.set_xlabel("Predicted Classes")
                                    ax.set_ylabel("Count")
                                    plt.xticks(rotation=45)
                                    st.pyplot(fig)
                                    plt.close()
                                    
                                else:
                                    # Multi-output
                                    for idx, target in enumerate(targets):
                                        unseen_df[f'Predicted_{target}'] = predictions[:, idx]
                                    
                                    st.markdown("### 🎯 Multi-Output Predictions")
                                    st.dataframe(unseen_df)
                                    
                                    # Show prediction distributions for each target
                                    st.markdown("### 📊 Prediction Distributions")
                                    for idx, target in enumerate(targets):
                                        pred_counts = pd.Series(predictions[:, idx]).value_counts()
                                        fig, ax = plt.subplots(figsize=(6, 4))
                                        pred_counts.plot(kind='bar', ax=ax)
                                        ax.set_title(f"Predictions for {target}")
                                        ax.set_xlabel("Predicted Classes")
                                        ax.set_ylabel("Count")
                                        plt.xticks(rotation=45)
                                        st.pyplot(fig)
                                        plt.close()
                                
                                # Download predictions
                                csv = unseen_df.to_csv(index=False)
                                st.download_button(
                                    label="📥 Download Predictions as CSV",
                                    data=csv,
                                    file_name="predictions_unseen_data.csv",
                                    mime="text/csv"
                                )
                    
                    with col2:
                        # If unseen data has target columns, evaluate performance
                        available_targets = [t for t in targets if t in unseen_df.columns]
                        
                        if available_targets:
                            st.markdown("### 📋 Evaluate on Unseen Data")
                            st.info("🎯 Target columns found in unseen data - evaluation possible!")
                            
                            if st.button("📊 Evaluate Performance", type="secondary"):
                                with st.spinner("📊 Evaluating performance..."):
                                    # Prepare data
                                    X_unseen = unseen_df[features]
                                    if normalize:
                                        scaler = MinMaxScaler()
                                        scaler.fit(st.session_state.df[features])
                                        X_unseen = pd.DataFrame(scaler.transform(X_unseen), columns=X_unseen.columns)
                                    
                                    predictions = st.session_state.clf.predict(X_unseen)
                                    
                                    if len(available_targets) == 1:
                                        y_true_unseen = unseen_df[available_targets[0]]
                                        unseen_acc = accuracy_score(y_true_unseen, predictions)
                                        
                                        st.metric("🔮 Unseen Data Accuracy", f"{unseen_acc:.4f}")
                                        
                                        # Classification report
                                        st.markdown("#### 📋 Classification Report")
                                        report = classification_report(y_true_unseen, predictions, output_dict=True)
                                        report_df = pd.DataFrame(report).transpose()
                                        st.dataframe(report_df.round(4))
                                        
                                        # Confusion matrix
                                        st.markdown("#### 🔄 Confusion Matrix")
                                        cm = confusion_matrix(y_true_unseen, predictions)
                                        fig, ax = plt.subplots(figsize=(6, 5))
                                        sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=ax)
                                        ax.set_xlabel('Predicted')
                                        ax.set_ylabel('True')
                                        ax.set_title('Unseen Data Confusion Matrix')
                                        st.pyplot(fig)
                                        plt.close()
                                    else:
                                        # Multi-output evaluation
                                        st.write("**Multi-output Unseen Data Results:**")
                                        for idx, target in enumerate(available_targets):
                                            if target in targets:
                                                target_idx = targets.index(target)
                                                y_true_unseen = unseen_df[target]
                                                y_pred_unseen = predictions[:, target_idx]
                                                unseen_acc = accuracy_score(y_true_unseen, y_pred_unseen)
                                                st.metric(f"🔮 {target} - Unseen Accuracy", f"{unseen_acc:.4f}")
                        else:
                            st.info("💡 No target columns in unseen data - prediction only mode")
            
            except Exception as e:
                st.error(f"❌ Error loading unseen data: {e}")

# Sidebar with additional info
st.sidebar.markdown("## ℹ️ About")
st.sidebar.markdown("""
This app allows you to:
- Upload CSV datasets
- Select features and targets
- Configure Random Forest parameters
- Train and evaluate models
- Support multi-output classification
""")

if st.session_state.df is not None:
    st.sidebar.markdown("## 📊 Dataset Info")
    st.sidebar.write(f"**Rows:** {st.session_state.df.shape[0]}")
    st.sidebar.write(f"**Columns:** {st.session_state.df.shape[1]}")
    
    if st.session_state.model_trained:
        st.sidebar.markdown("## 🎯 Model Status")
        st.sidebar.success("✅ Model Trained")
