import streamlit as st
import pandas as pd
import numpy as np
import os
import re
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, chi2
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from statsmodels.discrete.discrete_model import Logit
from sklearn.metrics import roc_curve, auc

# Set page config
st.set_page_config(
    page_title="Pediatric Nutrition & Outcomes Analysis",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply CSS styling
css_path = os.path.join(os.path.dirname(__file__), "index.css")
if os.path.exists(css_path):
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Application Title
st.markdown("<h1 style='text-align: center; color: black; font-weight: 700; margin-bottom: 25px;'>Pediatric Nutrition & Outcomes Analysis</h1>", unsafe_allow_html=True)

# Helper function to clean PIM2 Score
def parse_pim2(val):
    if pd.isna(val):
        return np.nan
    val_str = str(val).strip()
    try:
        return float(val_str)
    except ValueError:
        pass
    
    # Try using regex to find the first number
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", val_str)
    if match:
        return float(match.group(1))
    return np.nan

# Helper function to clean GOSE 6M
def parse_gose(val):
    if pd.isna(val):
        return np.nan
    val_str = str(val).strip()
    if val_str == '-':
        return np.nan
    try:
        return float(val_str)
    except ValueError:
        return np.nan

# Helper function for Chi-Square test of independence
def run_chi_square(ct):
    try:
        chi2_val, p_val, dof, expected = chi2_contingency(ct)
        return chi2_val, dof, p_val
    except Exception:
        return np.nan, np.nan, np.nan

# Helper function for Hosmer-Lemeshow test
def hosmer_lemeshow_test(y_true, y_prob, g=10):
    data = pd.DataFrame({'y': y_true, 'prob': y_prob})
    data = data.sort_values('prob')
    try:
        data['group'] = pd.qcut(data['prob'], g, labels=False, duplicates='drop')
    except ValueError:
        data['group'] = pd.cut(data['prob'], g, labels=False)
        
    hl_df = data.groupby('group').agg(
        obs_1=('y', 'sum'),
        obs_0=('y', lambda x: (x == 0).sum()),
        total=('y', 'count'),
        mean_prob=('prob', 'mean')
    )
    
    hl_df['exp_1'] = hl_df['total'] * hl_df['mean_prob']
    hl_df['exp_0'] = hl_df['total'] * (1.0 - hl_df['mean_prob'])
    
    chi_sq = 0.0
    for idx, row in hl_df.iterrows():
        e1 = row['exp_1']
        e0 = row['exp_0']
        o1 = row['obs_1']
        o0 = row['obs_0']
        
        term1 = ((o1 - e1) ** 2) / e1 if e1 > 0 else 0
        term2 = ((o0 - e0) ** 2) / e0 if e0 > 0 else 0
        chi_sq += term1 + term2
        
    df_hl = max(1, len(hl_df) - 2)
    p_value = 1.0 - chi2.cdf(chi_sq, df_hl)
    return chi_sq, df_hl, p_value

# Helper function to compute VIF & Tolerance
def calculate_collinearity(X_df):
    vifs = []
    tolerances = []
    cols = X_df.columns
    for col in cols:
        y_temp = X_df[col]
        X_temp = X_df.drop(columns=[col])
        if X_temp.shape[1] == 0:
            tolerances.append(1.0)
            vifs.append(1.0)
            continue
        X_temp = sm.add_constant(X_temp)
        try:
            model = OLS(y_temp, X_temp).fit()
            r_sq = model.rsquared
            tol = 1.0 - r_sq
            vif = 1.0 / tol if tol > 0 else np.inf
        except Exception:
            tol = 0.0
            vif = np.inf
        tolerances.append(tol)
        vifs.append(vif)
    return pd.DataFrame({'Tolerance': tolerances, 'VIF': vifs}, index=cols)

# Load data
@st.cache_data
def load_and_process_data(file_source):
    try:
        xl = pd.ExcelFile(file_source)
        df1 = xl.parse('Sheet1')
        df2 = xl.parse('Sheet2')
        
        # Merge Sheet1 and Sheet2 row-by-row
        # Since df2['sunject no'] is fully null, we align directly on the row index.
        shared_cols = set(df1.columns).intersection(set(df2.columns))
        df = df1.copy()
        
        # Fill nulls in df1 shared columns with values from df2
        for col in shared_cols:
            df[col] = df[col].fillna(df2[col])
            
        # Add columns unique to df2
        df2_only_cols = [c for c in df2.columns if c not in df1.columns]
        df = pd.concat([df, df2[df2_only_cols]], axis=1)
        
        # Clean specific columns
        df['PIM2 Score in %'] = df['PIM2 Score in %'].apply(parse_pim2)
        df['GOSE 6M'] = df['GOSE 6M'].apply(parse_gose)
        
        # Calculate daily averages
        kcal_kg_cols = [f'energy delivered kcal/kg/D{i}' for i in range(1, 11)]
        kcal_kg_cols = [c for c in kcal_kg_cols if c in df.columns]
        for c in kcal_kg_cols:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        if kcal_kg_cols:
            df['Mean Energy Delivered (kcal/kg/day)'] = df[kcal_kg_cols].mean(axis=1)
            
        protein_cols = [f'delivered PD{i}' for i in range(1, 11)]
        protein_cols = [c for c in protein_cols if c in df.columns]
        for c in protein_cols:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        if protein_cols:
            df['Mean Protein Delivered (g/day)'] = df[protein_cols].mean(axis=1)
            
        # Standardize other columns to float
        for col in ['total % calorie achived', '% of protein achieved ', 'LOS MV', 'LOS NICU', 'LOS HOSPITAL', 'GCS SCORE DISCHARGE', 'GOSR- 3M', 'GCS SCORE icu']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                
        return df, None
    except Exception as e:
        return None, str(e)

# Sidebar - Dataset Source
st.sidebar.markdown("<h3 style='color: black; font-weight: 600;'>Dataset Selection</h3>", unsafe_allow_html=True)
uploaded_file = st.sidebar.file_uploader("Upload your 'calorie protein.xlsx' dataset", type=["xlsx"])

# Default dataset path
default_path = r"e:\Nutrition_Analysis_App\calorie protein.xlsx"

if uploaded_file is not None:
    data_source = uploaded_file
    st.sidebar.success("Using uploaded file.")
else:
    if os.path.exists(default_path):
        data_source = default_path
        st.sidebar.info("Using default 'calorie protein.xlsx' dataset.")
    else:
        st.sidebar.error("Default dataset not found. Please upload the 'calorie protein.xlsx' file.")
        data_source = None

# Proceed only if data source is available
if data_source is not None:
    df, err = load_and_process_data(data_source)
    if err:
        st.error(f"Error loading dataset: {err}")
    else:
        # Save to session state
        st.session_state['df'] = df
        
        # Tabs for layout modules
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Dataset Overview", 
            "📈 Outcome Incidence Reports", 
            "🔬 Univariate Regression", 
            "🔍 Multivariate Regression"
        ])
        
        # Matplotlib grayscale theme helper
        def apply_monochrome_plot_style(ax):
            ax.set_facecolor('white')
            ax.spines['top'].set_color('black')
            ax.spines['bottom'].set_color('black')
            ax.spines['left'].set_color('black')
            ax.spines['right'].set_color('black')
            ax.spines['top'].set_linewidth(1.5)
            ax.spines['bottom'].set_linewidth(1.5)
            ax.spines['left'].set_linewidth(1.5)
            ax.spines['right'].set_linewidth(1.5)
            ax.xaxis.label.set_color('black')
            ax.yaxis.label.set_color('black')
            ax.title.set_color('black')
            ax.title.set_weight('bold')
            ax.title.set_fontsize(14)
            ax.xaxis.label.set_fontsize(12)
            ax.yaxis.label.set_fontsize(12)
            ax.xaxis.label.set_weight('bold')
            ax.yaxis.label.set_weight('bold')
            ax.tick_params(colors='black', labelsize=10)
            ax.grid(True, color='#e0e0e0', linestyle='--', linewidth=0.5)

        # TAB 1: DATASET OVERVIEW
        with tab1:
            st.markdown("<div class='section-header'>Dataset Merging and Profile Summary</div>", unsafe_allow_html=True)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"<div class='metric-card'><div class='metric-value'>{len(df)}</div><div class='metric-label'>Total Patients</div></div>", unsafe_allow_html=True)
            with col2:
                # Average calorie adequacy
                avg_cal = df['total % calorie achived'].mean()
                st.markdown(f"<div class='metric-card'><div class='metric-value'>{avg_cal:.1f}%</div><div class='metric-label'>Mean Calorie Adequacy</div></div>", unsafe_allow_html=True)
            with col3:
                # Average protein adequacy
                avg_prot = df['% of protein achieved '].mean()
                st.markdown(f"<div class='metric-card'><div class='metric-value'>{avg_prot:.1f}%</div><div class='metric-label'>Mean Protein Adequacy</div></div>", unsafe_allow_html=True)
                
            st.markdown("<div class='subsection-header'>Merged Dataset Sample View</div>", unsafe_allow_html=True)
            cols_to_show = [
                'SUBJECT NO', 'Age(YR)', 'Sex (Male=1, Female=2)', 'GCS SCORE icu', 'PIM2 Score in %',
                'total % calorie achived', '% of protein achieved ',
                'Mean Energy Delivered (kcal/kg/day)', 'LOS HOSPITAL', 'GCS SCORE DISCHARGE'
            ]
            cols_to_show = [c for c in cols_to_show if c in df.columns]
            st.dataframe(df[cols_to_show].head(10), use_container_width=True)
            
            # Missing values summary
            st.markdown("<div class='subsection-header'>Key Variables Profiling</div>", unsafe_allow_html=True)
            profile_data = []
            for col in cols_to_show:
                profile_data.append({
                    'Variable Name': col,
                    'Data Type': str(df[col].dtype),
                    'Missing Count': int(df[col].isnull().sum()),
                    'Mean': f"{df[col].mean():.3f}" if np.issubdtype(df[col].dtype, np.number) else "N/A",
                    'Std Dev': f"{df[col].std():.3f}" if np.issubdtype(df[col].dtype, np.number) else "N/A",
                    'Min': f"{df[col].min():.1f}" if np.issubdtype(df[col].dtype, np.number) else "N/A",
                    'Max': f"{df[col].max():.1f}" if np.issubdtype(df[col].dtype, np.number) else "N/A"
                })
            profile_df = pd.DataFrame(profile_data)
            st.dataframe(profile_df, use_container_width=True)

        # TAB 2: OUTCOME INCIDENCE REPORTS
        with tab2:
            st.markdown("<div class='section-header'>Outcome Rate (Incidence) Reports</div>", unsafe_allow_html=True)
            st.markdown("<div class='info-box'><div class='info-text'><strong>Note on Terminology:</strong> To reflect clinical epidemiological parameters, all outcome rate reporting in this application strictly uses the term <strong>'incidence'</strong> (representing the occurrence of outcomes or clinical endpoints within this patient cohort) rather than 'prevalence'.</div></div>", unsafe_allow_html=True)
            
            # Select outcome to calculate incidence
            col_sel1, col_sel2 = st.columns([1, 1])
            with col_sel1:
                outcome_options = ['LOS HOSPITAL', 'LOS NICU', 'LOS MV', 'GCS SCORE DISCHARGE', 'GOSE 6M']
                outcome_var = st.selectbox("Select Outcome Variable for Incidence Report", outcome_options, key="inc_out_var")
            with col_sel2:
                # Default cutoffs
                if outcome_var == 'GCS SCORE DISCHARGE':
                    cutoff = st.number_input("Define poor GCS threshold (values <= than this count as incidence)", value=8.0, step=1.0)
                    op_type = "less_or_equal"
                elif outcome_var == 'GOSE 6M':
                    cutoff = st.number_input("Define poor recovery GOSE threshold (values <= than this count as incidence)", value=4.0, step=1.0)
                    op_type = "less_or_equal"
                else:
                    cutoff = st.number_input("Define prolonged stay threshold in days (values > than this count as incidence)", value=7.0, step=1.0)
                    op_type = "greater"
                    
            # Adequacy variable selection for cross-tabulation
            col_sel3, col_sel4 = st.columns([1, 1])
            with col_sel3:
                adequacy_var = st.selectbox("Select Adequacy Variable for Breakdown", 
                                            ['total % calorie achived', '% of protein achieved ', 'Mean Energy Delivered (kcal/kg/day)'], 
                                            key="inc_adeq_var")
            with col_sel4:
                # Grouping thresholds
                if adequacy_var == 'Mean Energy Delivered (kcal/kg/day)':
                    low_th = st.number_input("Low adequacy limit (kcal/kg/day)", value=20.0, step=5.0)
                    high_th = st.number_input("High adequacy limit (kcal/kg/day)", value=40.0, step=5.0)
                    labels = [f"Low (< {low_th})", f"Moderate ({low_th}-{high_th})", f"High (> {high_th})"]
                else:
                    low_th = st.number_input("Low adequacy limit (%)", value=70.0, step=5.0)
                    high_th = st.number_input("High adequacy limit (%)", value=100.0, step=5.0)
                    labels = [f"Inadequate (< {low_th}%)", f"Adequate ({low_th}-{high_th}%)", f"High (> {high_th}%)"]
                    
            # Prepare data
            df_inc = df[[outcome_var, adequacy_var]].dropna().copy()
            
            # Binary Outcome Classification
            if op_type == "greater":
                df_inc['Binary_Outcome'] = (df_inc[outcome_var] > cutoff).astype(int)
                outcome_label = f"{outcome_var} > {cutoff} Days"
            else:
                df_inc['Binary_Outcome'] = (df_inc[outcome_var] <= cutoff).astype(int)
                outcome_label = f"{outcome_var} <= {cutoff}"
                
            # Categorize adequacy
            def get_group(val):
                if val < low_th:
                    return labels[0]
                elif val <= high_th:
                    return labels[1]
                else:
                    return labels[2]
            df_inc['Adequacy_Group'] = df_inc[adequacy_var].apply(get_group)
            
            # Cross tabulation table
            ct = pd.crosstab(df_inc['Adequacy_Group'], df_inc['Binary_Outcome'])
            # Ensure index labels are ordered correctly
            available_labels = [l for l in labels if l in ct.index]
            ct = ct.reindex(available_labels)
            
            # Fill missing columns if any
            if 0 not in ct.columns:
                ct[0] = 0
            if 1 not in ct.columns:
                ct[1] = 0
                
            ct['Total'] = ct[0] + ct[1]
            ct['Incidence Count'] = ct[1]
            ct['Incidence Rate (%)'] = (ct[1] / ct['Total'] * 100).round(2)
            
            # Calculate 95% CI for incidence rate
            ci_lower = []
            ci_upper = []
            for _, row in ct.iterrows():
                n = row['Total']
                p = row['Incidence Count'] / n if n > 0 else 0
                se = np.sqrt(p * (1 - p) / n) if n > 0 else 0
                # Wald CI bounded between 0 and 1
                lower = max(0, p - 1.96 * se) * 100
                upper = min(1, p + 1.96 * se) * 100
                ci_lower.append(f"{lower:.1f}%")
                ci_upper.append(f"{upper:.1f}%")
            
            ct['95% CI (Lower)'] = ci_lower
            ct['95% CI (Upper)'] = ci_upper
            
            # Reorder columns
            display_ct = ct[['Total', 'Incidence Count', 'Incidence Rate (%)', '95% CI (Lower)', '95% CI (Upper)']]
            
            st.markdown(f"<div class='subsection-header'>Incidence of {outcome_label} by {adequacy_var} Group</div>", unsafe_allow_html=True)
            st.write(display_ct)
            
            # Chi-square Test
            chi2_val, dof, p_val = run_chi_square(ct[[0, 1]])
            
            st.markdown("<div class='subsection-header'>Chi-Square Test of Independence (SPSS Output Style)</div>", unsafe_allow_html=True)
            chi_data = [
                {'Test': 'Pearson Chi-Square', 'Value': f"{chi2_val:.3f}" if not pd.isna(chi2_val) else "N/A", 'df': str(dof), 'Asymptotic Significance (2-sided)': f"{p_val:.4f}" if not pd.isna(p_val) else "N/A"},
                {'Test': 'N of Valid Cases', 'Value': str(len(df_inc)), 'df': '', 'Asymptotic Significance (2-sided)': ''}
            ]
            st.table(pd.DataFrame(chi_data))
            
            # Grayscale Visualization
            fig, ax = plt.subplots(figsize=(8, 4))
            rates = ct['Incidence Rate (%)'].values
            categories = ct.index.values
            
            # Bar plot in black/gray hatched bars
            bars = ax.bar(categories, rates, color='white', edgecolor='black', hatch='//', linewidth=1.5, width=0.5)
            
            # Add value labels above bars
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}%',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),  # 3 points vertical offset
                            textcoords="offset points",
                            ha='center', va='bottom', color='black', fontweight='bold', fontsize=10)
                            
            ax.set_title(f"Incidence Rate of {outcome_label} by {adequacy_var} Categories", fontsize=12)
            ax.set_ylabel("Incidence Rate (%)")
            ax.set_ylim(0, 110)
            apply_monochrome_plot_style(ax)
            
            st.pyplot(fig)

        # TAB 3: UNIVARIATE REGRESSION
        with tab3:
            st.markdown("<div class='section-header'>Univariate Regression Module</div>", unsafe_allow_html=True)
            
            col_reg1, col_reg2, col_reg3 = st.columns([1, 1, 1])
            with col_reg1:
                predictor = st.selectbox("Select Independent Variable (Predictor)", 
                                         ['total % calorie achived', '% of protein achieved ', 'Mean Energy Delivered (kcal/kg/day)', 'Mean Protein Delivered (g/day)', 'Age(YR)', 'GCS SCORE icu', 'PIM2 Score in %'],
                                         key="uni_pred")
            with col_reg2:
                outcome = st.selectbox("Select Dependent Variable (Outcome)",
                                       ['LOS HOSPITAL', 'LOS NICU', 'LOS MV', 'GCS SCORE DISCHARGE', 'GOSE 6M'],
                                       key="uni_out")
            with col_reg3:
                reg_type = st.radio("Regression Type", ["Linear Regression (Continuous Outcome)", "Logistic Regression (Binary Outcome)"])
                
            # Prepare data
            df_reg = df[[predictor, outcome]].dropna().copy()
            df_reg = df_reg[np.isfinite(df_reg[predictor]) & np.isfinite(df_reg[outcome])]
            
            if len(df_reg) < 5:
                st.warning("Insufficient data (fewer than 5 observations) after dropping missing values.")
            else:
                if reg_type == "Linear Regression (Continuous Outcome)":
                    X = df_reg[predictor]
                    y = df_reg[outcome]
                    X_with_const = sm.add_constant(X)
                    
                    try:
                        model = OLS(y, X_with_const).fit()
                        
                        # Model Summary
                        st.markdown("<div class='subsection-header'>Model Summary</div>", unsafe_allow_html=True)
                        r = np.sqrt(model.rsquared)
                        std_error = np.sqrt(model.mse_resid)
                        model_summary = pd.DataFrame({
                            'R': [f"{r:.3f}"],
                            'R Square': [f"{model.rsquared:.3f}"],
                            'Adjusted R Square': [f"{model.rsquared_adj:.3f}"],
                            'Std. Error of the Estimate': [f"{std_error:.3f}"]
                        })
                        st.table(model_summary)
                        
                        # ANOVA Table
                        st.markdown("<div class='subsection-header'>ANOVA</div>", unsafe_allow_html=True)
                        anova_df = pd.DataFrame({
                            'Model': ['Regression', 'Residual', 'Total'],
                            'Sum of Squares': [f"{model.ess:.3f}", f"{model.ssr:.3f}", f"{(model.ess + model.ssr):.3f}"],
                            'df': [int(model.df_model), int(model.df_resid), int(model.df_model + model.df_resid)],
                            'Mean Square': [f"{(model.ess / model.df_model):.3f}" if model.df_model > 0 else "N/A", f"{model.mse_resid:.3f}", ''],
                            'F': [f"{model.fvalue:.3f}" if model.df_model > 0 else "N/A", '', ''],
                            'Sig.': [f"{model.f_pvalue:.4f}" if model.df_model > 0 else "N/A", '', '']
                        })
                        st.table(anova_df)
                        
                        # Coefficients Table
                        st.markdown("<div class='subsection-header'>Coefficients</div>", unsafe_allow_html=True)
                        conf_int = model.conf_int()
                        
                        # Standardized Beta calculation
                        sd_x = np.std(X)
                        sd_y = np.std(y)
                        beta_const = ""
                        beta_pred = f"{(model.params[predictor] * sd_x / sd_y):.3f}" if sd_y > 0 else "0.000"
                        
                        coef_df = pd.DataFrame({
                            'Model': ['(Constant)', predictor],
                            'Unstandardized B': [f"{model.params['const']:.3f}", f"{model.params[predictor]:.3f}"],
                            'Std. Error': [f"{model.bse['const']:.3f}", f"{model.bse[predictor]:.3f}"],
                            'Standardized Beta': [beta_const, beta_pred],
                            't': [f"{model.tvalues['const']:.3f}", f"{model.tvalues[predictor]:.3f}"],
                            'Sig.': [f"{model.pvalues['const']:.4f}", f"{model.pvalues[predictor]:.4f}"],
                            '95.0% Confidence Interval Lower': [f"{conf_int[0]['const']:.3f}", f"{conf_int[0][predictor]:.3f}"],
                            '95.0% Confidence Interval Upper': [f"{conf_int[1]['const']:.3f}", f"{conf_int[1][predictor]:.3f}"]
                        })
                        st.table(coef_df)
                        
                        # Grayscale Scatter Plot
                        st.markdown("<div class='subsection-header'>Regression Line Plot</div>", unsafe_allow_html=True)
                        fig, ax = plt.subplots(figsize=(8, 5))
                        ax.scatter(X, y, facecolors='none', edgecolors='black', linewidths=1.5, s=40, label="Observed")
                        
                        # Predict line
                        x_line = np.linspace(X.min(), X.max(), 100)
                        y_line = model.params['const'] + model.params[predictor] * x_line
                        ax.plot(x_line, y_line, color='black', linewidth=2, label="Fit Line")
                        
                        apply_monochrome_plot_style(ax)
                        ax.set_xlabel(predictor)
                        ax.set_ylabel(outcome)
                        ax.set_title(f"Univariate Linear Regression: {outcome} vs {predictor}")
                        ax.legend(frameon=True, facecolor='white', edgecolor='black')
                        st.pyplot(fig)
                        
                    except Exception as e:
                        st.error(f"Failed to fit OLS regression: {e}")
                        
                else:
                    # Logistic Regression
                    st.markdown("<div class='subsection-header'>Logistic Binary Classification Threshold</div>", unsafe_allow_html=True)
                    if outcome == 'GCS SCORE DISCHARGE' or outcome == 'GOSE 6M':
                        log_cutoff = st.number_input("Define Binary Outcome Threshold (values <= than this count as 1, others as 0)", value=8.0, step=1.0, key="uni_log_cut")
                        df_reg['Binary_Outcome'] = (df_reg[outcome] <= log_cutoff).astype(int)
                        outcome_bin_label = f"Poor Outcome ({outcome} <= {log_cutoff})"
                    else:
                        log_cutoff = st.number_input("Define Binary Outcome Threshold (values > than this count as 1, others as 0)", value=7.0, step=1.0, key="uni_log_cut")
                        df_reg['Binary_Outcome'] = (df_reg[outcome] > log_cutoff).astype(int)
                        outcome_bin_label = f"Prolonged Stay ({outcome} > {log_cutoff} days)"
                        
                    y_log = df_reg['Binary_Outcome']
                    X_log = df_reg[predictor]
                    X_log_const = sm.add_constant(X_log)
                    
                    # Ensure both classes are present
                    if y_log.nunique() < 2:
                        st.error("Cannot perform logistic regression: outcome variable has only one class.")
                    else:
                        try:
                            # Fit Logit
                            logit_model = Logit(y_log, X_log_const).fit(disp=False)
                            
                            # Omnibus Tests (Model Fit stats)
                            st.markdown("<div class='subsection-header'>Model Fit and Omnibus Tests</div>", unsafe_allow_html=True)
                            n_obs = len(y_log)
                            # Likelihood Ratio test
                            llr_val = logit_model.llr
                            llr_p = logit_model.llr_pvalue
                            llr_df = logit_model.df_model
                            
                            # R-Squares
                            cs_r2 = 1.0 - np.exp(-llr_val / n_obs)
                            nk_r2 = cs_r2 / (1.0 - np.exp(2.0 * logit_model.llnull / n_obs))
                            
                            omni_df = pd.DataFrame({
                                'Test': ['Model Chi-Square'],
                                'Chi-Square': [f"{llr_val:.3f}"],
                                'df': [int(llr_df)],
                                'Sig.': [f"{llr_p:.4f}"]
                            })
                            st.table(omni_df)
                            
                            model_fit_df = pd.DataFrame({
                                '-2 Log likelihood': [f"{-2.0 * logit_model.llf:.3f}"],
                                'Cox & Snell R Square': [f"{cs_r2:.3f}"],
                                'Nagelkerke R Square': [f"{nk_r2:.3f}"]
                            })
                            st.table(model_fit_df)
                            
                            # Hosmer-Lemeshow Goodness of Fit Test
                            try:
                                hl_chi, hl_df_val, hl_p = hosmer_lemeshow_test(y_log, logit_model.predict(X_log_const))
                                hl_table = pd.DataFrame({
                                    'Hosmer-Lemeshow Chi-Square': [f"{hl_chi:.3f}"],
                                    'df': [int(hl_df_val)],
                                    'Sig.': [f"{hl_p:.4f}"]
                                })
                                st.table(hl_table)
                            except Exception as hl_err:
                                st.caption(f"Hosmer-Lemeshow test skipped: {hl_err}")
                                
                            # Variables in the Equation Table
                            st.markdown("<div class='subsection-header'>Variables in the Equation</div>", unsafe_allow_html=True)
                            params = logit_model.params
                            bse = logit_model.bse
                            wald = (params / bse) ** 2
                            pvals = logit_model.pvalues
                            exp_b = np.exp(params)
                            conf_int_logit = np.exp(logit_model.conf_int())
                            
                            eq_df = pd.DataFrame({
                                'Variable': [predictor, 'Constant'],
                                'B': [f"{params[predictor]:.3f}", f"{params['const']:.3f}"],
                                'S.E.': [f"{bse[predictor]:.3f}", f"{bse['const']:.3f}"],
                                'Wald': [f"{wald[predictor]:.3f}", f"{wald['const']:.3f}"],
                                'df': [1, 1],
                                'Sig.': [f"{pvals[predictor]:.4f}", f"{pvals['const']:.4f}"],
                                'Exp(B) (Odds Ratio)': [f"{exp_b[predictor]:.3f}", f"{exp_b['const']:.3f}"],
                                '95.0% CI Lower for Exp(B)': [f"{conf_int_logit[0][predictor]:.3f}", ''],
                                '95.0% CI Upper for Exp(B)': [f"{conf_int_logit[1][predictor]:.3f}", '']
                            })
                            st.table(eq_df)
                            
                            # Classification Table
                            st.markdown("<div class='subsection-header'>Classification Table</div>", unsafe_allow_html=True)
                            preds = (logit_model.predict(X_log_const) >= 0.5).astype(int)
                            cm = pd.crosstab(y_log, preds, rownames=['Observed'], colnames=['Predicted'])
                            
                            # Ensure full 2x2 structure
                            for label in [0, 1]:
                                if label not in cm.columns:
                                    cm[label] = 0
                                if label not in cm.index:
                                    cm.loc[label] = 0
                            cm = cm.reindex(index=[0, 1], columns=[0, 1])
                            
                            p0 = cm.loc[0, 0] / (cm.loc[0, 0] + cm.loc[0, 1]) * 100 if (cm.loc[0, 0] + cm.loc[0, 1]) > 0 else 0
                            p1 = cm.loc[1, 1] / (cm.loc[1, 0] + cm.loc[1, 1]) * 100 if (cm.loc[1, 0] + cm.loc[1, 1]) > 0 else 0
                            total_correct = (cm.loc[0, 0] + cm.loc[1, 1]) / len(y_log) * 100
                            
                            class_df = pd.DataFrame({
                                'Observed Class': ['0 (Negative)', '1 (Positive)', 'Overall Percentage'],
                                'Predicted 0': [str(cm.loc[0, 0]), str(cm.loc[1, 0]), ''],
                                'Predicted 1': [str(cm.loc[0, 1]), str(cm.loc[1, 1]), ''],
                                'Percentage Correct': [f"{p0:.1f}%", f"{p1:.1f}%", f"{total_correct:.1f}%"]
                            })
                            st.table(class_df)
                            
                            # Grayscale ROC Curve
                            st.markdown("<div class='subsection-header'>ROC Curve (Strictly Black Ink)</div>", unsafe_allow_html=True)
                            fpr, tpr, _ = roc_curve(y_log, logit_model.predict(X_log_const))
                            roc_auc = auc(fpr, tpr)
                            
                            fig, ax = plt.subplots(figsize=(6, 5))
                            ax.plot(fpr, tpr, color='black', linewidth=2, label=f'ROC curve (area = {roc_auc:.3f})')
                            ax.plot([0, 1], [0, 1], color='black', linestyle='--', linewidth=1.5)
                            ax.set_xlim([0.0, 1.0])
                            ax.set_ylim([0.0, 1.05])
                            ax.set_xlabel('1 - Specificity (False Positive Rate)')
                            ax.set_ylabel('Sensitivity (True Positive Rate)')
                            ax.set_title('Receiver Operating Characteristic (ROC) Curve')
                            apply_monochrome_plot_style(ax)
                            ax.legend(frameon=True, facecolor='white', edgecolor='black', loc="lower right")
                            st.pyplot(fig)
                            
                        except Exception as e:
                            st.error(f"Failed to fit Logit regression: {e}")

        # TAB 4: MULTIVARIATE REGRESSION
        with tab4:
            st.markdown("<div class='section-header'>Multivariate Regression Module</div>", unsafe_allow_html=True)
            
            # Outcome variable
            col_mul1, col_mul2 = st.columns([1, 1])
            with col_mul1:
                mul_outcome = st.selectbox("Select Dependent Variable (Outcome)",
                                           ['LOS HOSPITAL', 'LOS NICU', 'LOS MV', 'GCS SCORE DISCHARGE', 'GOSE 6M'],
                                           key="mul_out")
            with col_mul2:
                mul_reg_type = st.radio("Regression Type", ["Linear Regression (Continuous Outcome)", "Logistic Regression (Binary Outcome)"], key="mul_type")
                
            # Predictors Selection
            st.markdown("<div class='subsection-header'>Select Predictors (Independent Variables)</div>", unsafe_allow_html=True)
            predictor_options = [
                'total % calorie achived', '% of protein achieved ',
                'Mean Energy Delivered (kcal/kg/day)', 'Mean Protein Delivered (g/day)',
                'Age(YR)', 'Sex (Male=1, Female=2)', 'GCS SCORE icu', 'PIM2 Score in %'
            ]
            
            # Create columns for nice checkbox layout
            chk_cols = st.columns(4)
            selected_preds = []
            for idx, pred_opt in enumerate(predictor_options):
                col_idx = idx % 4
                with chk_cols[col_idx]:
                    if st.checkbox(pred_opt, value=(pred_opt in ['total % calorie achived', 'Age(YR)', 'GCS SCORE icu']), key=f"chk_{pred_opt}"):
                        selected_preds.append(pred_opt)
                        
            if not selected_preds:
                st.info("Please select at least one predictor variable.")
            else:
                # Prepare data
                all_vars = selected_preds + [mul_outcome]
                df_mul = df[all_vars].dropna().copy()
                # Cast everything to float
                for var in all_vars:
                    df_mul[var] = pd.to_numeric(df_mul[var], errors='coerce')
                df_mul = df_mul.dropna()
                
                if len(df_mul) < (len(selected_preds) + 5):
                    st.warning("Insufficient valid observations after dropping rows with missing values.")
                else:
                    X_mul = df_mul[selected_preds]
                    
                    if mul_reg_type == "Linear Regression (Continuous Outcome)":
                        y_mul = df_mul[mul_outcome]
                        X_mul_const = sm.add_constant(X_mul)
                        
                        try:
                            mul_model = OLS(y_mul, X_mul_const).fit()
                            
                            # Model Summary
                            st.markdown("<div class='subsection-header'>Model Summary</div>", unsafe_allow_html=True)
                            r = np.sqrt(mul_model.rsquared)
                            std_error = np.sqrt(mul_model.mse_resid)
                            model_summary = pd.DataFrame({
                                'R': [f"{r:.3f}"],
                                'R Square': [f"{mul_model.rsquared:.3f}"],
                                'Adjusted R Square': [f"{mul_model.rsquared_adj:.3f}"],
                                'Std. Error of the Estimate': [f"{std_error:.3f}"]
                            })
                            st.table(model_summary)
                            
                            # ANOVA
                            st.markdown("<div class='subsection-header'>ANOVA</div>", unsafe_allow_html=True)
                            anova_df = pd.DataFrame({
                                'Model': ['Regression', 'Residual', 'Total'],
                                'Sum of Squares': [f"{mul_model.ess:.3f}", f"{mul_model.ssr:.3f}", f"{(mul_model.ess + mul_model.ssr):.3f}"],
                                'df': [int(mul_model.df_model), int(mul_model.df_resid), int(mul_model.df_model + mul_model.df_resid)],
                                'Mean Square': [f"{(mul_model.ess / mul_model.df_model):.3f}" if mul_model.df_model > 0 else "N/A", f"{mul_model.mse_resid:.3f}", ''],
                                'F': [f"{mul_model.fvalue:.3f}" if mul_model.df_model > 0 else "N/A", '', ''],
                                'Sig.': [f"{mul_model.f_pvalue:.4f}" if mul_model.df_model > 0 else "N/A", '', '']
                            })
                            st.table(anova_df)
                            
                            # Coefficients Table with Collinearity Stats (Tolerance and VIF)
                            st.markdown("<div class='subsection-header'>Coefficients (with Collinearity Diagnostics)</div>", unsafe_allow_html=True)
                            conf_int = mul_model.conf_int()
                            collin_df = calculate_collinearity(X_mul)
                            
                            # Compute Standardized Betas
                            betas = []
                            sd_y = np.std(y_mul)
                            for pred in selected_preds:
                                sd_x = np.std(X_mul[pred])
                                b = mul_model.params[pred]
                                beta = (b * sd_x / sd_y) if sd_y > 0 else 0
                                betas.append(f"{beta:.3f}")
                                
                            coef_data = []
                            # Constant row
                            coef_data.append({
                                'Model': '(Constant)',
                                'Unstandardized B': f"{mul_model.params['const']:.3f}",
                                'Std. Error': f"{mul_model.bse['const']:.3f}",
                                'Standardized Beta': '',
                                't': f"{mul_model.tvalues['const']:.3f}",
                                'Sig.': f"{mul_model.pvalues['const']:.4f}",
                                '95% CI Lower': f"{conf_int[0]['const']:.3f}",
                                '95% CI Upper': f"{conf_int[1]['const']:.3f}",
                                'Tolerance': '',
                                'VIF': ''
                            })
                            
                            # Predictor rows
                            for idx, pred in enumerate(selected_preds):
                                coef_data.append({
                                    'Model': pred,
                                    'Unstandardized B': f"{mul_model.params[pred]:.3f}",
                                    'Std. Error': f"{mul_model.bse[pred]:.3f}",
                                    'Standardized Beta': betas[idx],
                                    't': f"{mul_model.tvalues[pred]:.3f}",
                                    'Sig.': f"{mul_model.pvalues[pred]:.4f}",
                                    '95% CI Lower': f"{conf_int[0][pred]:.3f}",
                                    '95% CI Upper': f"{conf_int[1][pred]:.3f}",
                                    'Tolerance': f"{collin_df.loc[pred, 'Tolerance']:.3f}",
                                    'VIF': f"{collin_df.loc[pred, 'VIF']:.3f}" if collin_df.loc[pred, 'VIF'] != np.inf else "Infinity"
                                })
                                
                            st.table(pd.DataFrame(coef_data))
                            
                        except Exception as e:
                            st.error(f"Failed to fit OLS regression: {e}")
                            
                    else:
                        # Logistic Regression
                        st.markdown("<div class='subsection-header'>Logistic Binary Classification Threshold</div>", unsafe_allow_html=True)
                        if mul_outcome == 'GCS SCORE DISCHARGE' or mul_outcome == 'GOSE 6M':
                            log_cutoff = st.number_input("Define Binary Outcome Threshold (values <= than this count as 1, others as 0)", value=8.0, step=1.0, key="mul_log_cut")
                            df_mul['Binary_Outcome'] = (df_mul[mul_outcome] <= log_cutoff).astype(int)
                            outcome_bin_label = f"Poor Outcome ({mul_outcome} <= {log_cutoff})"
                        else:
                            log_cutoff = st.number_input("Define Binary Outcome Threshold (values > than this count as 1, others as 0)", value=7.0, step=1.0, key="mul_log_cut")
                            df_mul['Binary_Outcome'] = (df_mul[mul_outcome] > log_cutoff).astype(int)
                            outcome_bin_label = f"Prolonged Stay ({mul_outcome} > {log_cutoff} days)"
                            
                        y_mul_log = df_mul['Binary_Outcome']
                        X_mul_log_const = sm.add_constant(X_mul)
                        
                        if y_mul_log.nunique() < 2:
                            st.error("Cannot perform logistic regression: outcome variable has only one class.")
                        else:
                            try:
                                logit_model = Logit(y_mul_log, X_mul_log_const).fit(disp=False)
                                
                                # Omnibus Tests
                                st.markdown("<div class='subsection-header'>Model Fit and Omnibus Tests</div>", unsafe_allow_html=True)
                                n_obs = len(y_mul_log)
                                llr_val = logit_model.llr
                                llr_p = logit_model.llr_pvalue
                                llr_df = logit_model.df_model
                                
                                cs_r2 = 1.0 - np.exp(-llr_val / n_obs)
                                nk_r2 = cs_r2 / (1.0 - np.exp(2.0 * logit_model.llnull / n_obs))
                                
                                omni_df = pd.DataFrame({
                                    'Test': ['Model Chi-Square'],
                                    'Chi-Square': [f"{llr_val:.3f}"],
                                    'df': [int(llr_df)],
                                    'Sig.': [f"{llr_p:.4f}"]
                                })
                                st.table(omni_df)
                                
                                model_fit_df = pd.DataFrame({
                                    '-2 Log likelihood': [f"{-2.0 * logit_model.llf:.3f}"],
                                    'Cox & Snell R Square': [f"{cs_r2:.3f}"],
                                    'Nagelkerke R Square': [f"{nk_r2:.3f}"]
                                })
                                st.table(model_fit_df)
                                
                                # Hosmer-Lemeshow Goodness of Fit Test
                                try:
                                    hl_chi, hl_df_val, hl_p = hosmer_lemeshow_test(y_mul_log, logit_model.predict(X_mul_log_const))
                                    hl_table = pd.DataFrame({
                                        'Hosmer-Lemeshow Chi-Square': [f"{hl_chi:.3f}"],
                                        'df': [int(hl_df_val)],
                                        'Sig.': [f"{hl_p:.4f}"]
                                    })
                                    st.table(hl_table)
                                except Exception as hl_err:
                                    st.caption(f"Hosmer-Lemeshow test skipped: {hl_err}")
                                    
                                # Variables in the Equation Table (with Collinearity stats!)
                                st.markdown("<div class='subsection-header'>Variables in the Equation (with Collinearity Diagnostics)</div>", unsafe_allow_html=True)
                                params = logit_model.params
                                bse = logit_model.bse
                                wald = (params / bse) ** 2
                                pvals = logit_model.pvalues
                                exp_b = np.exp(params)
                                conf_int_logit = np.exp(logit_model.conf_int())
                                collin_df = calculate_collinearity(X_mul)
                                
                                eq_data = []
                                for idx, pred in enumerate(selected_preds):
                                    eq_data.append({
                                        'Variable': pred,
                                        'B': f"{params[pred]:.3f}",
                                        'S.E.': f"{bse[pred]:.3f}",
                                        'Wald': f"{wald[pred]:.3f}",
                                        'df': 1,
                                        'Sig.': f"{pvals[pred]:.4f}",
                                        'Exp(B) (Odds Ratio)': f"{exp_b[pred]:.3f}",
                                        '95% CI Lower for Exp(B)': f"{conf_int_logit[0][pred]:.3f}",
                                        '95% CI Upper for Exp(B)': f"{conf_int_logit[1][pred]:.3f}",
                                        'Tolerance': f"{collin_df.loc[pred, 'Tolerance']:.3f}",
                                        'VIF': f"{collin_df.loc[pred, 'VIF']:.3f}" if collin_df.loc[pred, 'VIF'] != np.inf else "Infinity"
                                    })
                                    
                                eq_data.append({
                                    'Variable': 'Constant',
                                    'B': f"{params['const']:.3f}",
                                    'S.E.': f"{bse['const']:.3f}",
                                    'Wald': f"{wald['const']:.3f}",
                                    'df': 1,
                                    'Sig.': f"{pvals['const']:.4f}",
                                    'Exp(B) (Odds Ratio)': f"{exp_b['const']:.3f}",
                                    '95% CI Lower for Exp(B)': '',
                                    '95% CI Upper for Exp(B)': '',
                                    'Tolerance': '',
                                    'VIF': ''
                                })
                                st.table(pd.DataFrame(eq_data))
                                
                                # Classification Table
                                st.markdown("<div class='subsection-header'>Classification Table</div>", unsafe_allow_html=True)
                                preds = (logit_model.predict(X_mul_log_const) >= 0.5).astype(int)
                                cm = pd.crosstab(y_mul_log, preds, rownames=['Observed'], colnames=['Predicted'])
                                
                                for label in [0, 1]:
                                    if label not in cm.columns:
                                        cm[label] = 0
                                    if label not in cm.index:
                                        cm.loc[label] = 0
                                cm = cm.reindex(index=[0, 1], columns=[0, 1])
                                
                                p0 = cm.loc[0, 0] / (cm.loc[0, 0] + cm.loc[0, 1]) * 100 if (cm.loc[0, 0] + cm.loc[0, 1]) > 0 else 0
                                p1 = cm.loc[1, 1] / (cm.loc[1, 0] + cm.loc[1, 1]) * 100 if (cm.loc[1, 0] + cm.loc[1, 1]) > 0 else 0
                                total_correct = (cm.loc[0, 0] + cm.loc[1, 1]) / len(y_mul_log) * 100
                                
                                class_df = pd.DataFrame({
                                    'Observed Class': ['0 (Negative)', '1 (Positive)', 'Overall Percentage'],
                                    'Predicted 0': [str(cm.loc[0, 0]), str(cm.loc[1, 0]), ''],
                                    'Predicted 1': [str(cm.loc[0, 1]), str(cm.loc[1, 1]), ''],
                                    'Percentage Correct': [f"{p0:.1f}%", f"{p1:.1f}%", f"{total_correct:.1f}%"]
                                })
                                st.table(class_df)
                                
                                # Grayscale ROC Curve
                                st.markdown("<div class='subsection-header'>ROC Curve (Strictly Black Ink)</div>", unsafe_allow_html=True)
                                fpr, tpr, _ = roc_curve(y_mul_log, logit_model.predict(X_mul_log_const))
                                roc_auc = auc(fpr, tpr)
                                
                                fig, ax = plt.subplots(figsize=(6, 5))
                                ax.plot(fpr, tpr, color='black', linewidth=2, label=f'ROC curve (area = {roc_auc:.3f})')
                                ax.plot([0, 1], [0, 1], color='black', linestyle='--', linewidth=1.5)
                                ax.set_xlim([0.0, 1.0])
                                ax.set_ylim([0.0, 1.05])
                                ax.set_xlabel('1 - Specificity (False Positive Rate)')
                                ax.set_ylabel('Sensitivity (True Positive Rate)')
                                ax.set_title('Receiver Operating Characteristic (ROC) Curve')
                                apply_monochrome_plot_style(ax)
                                ax.legend(frameon=True, facecolor='white', edgecolor='black', loc="lower right")
                                st.pyplot(fig)
                                
                            except Exception as e:
                                st.error(f"Failed to fit Logit regression: {e}")
else:
    st.info("Please upload a file or make sure 'calorie protein.xlsx' is present in the workspace.")
