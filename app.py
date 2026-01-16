import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import copy



def simplex_algorithm(c, A, b, signs):
    
    iterations_data = []
    
    # ---------------------------------------------------------
    # [SHAHEEN'S PART]
    
    # Big-M constant setup
    M = 10000.0
    
    num_vars = len(c)
    num_cons = len(b)
    
    # Identify variable types based on signs
    slacks = []
    surplus = []
    artificial = []
    
    for i, sign in enumerate(signs):
        if sign == "<=":
            slacks.append(i)
        elif sign == ">=":
            surplus.append(i)
            artificial.append(i)
        elif sign == "=":
            artificial.append(i)
            
    total_cols = num_vars + len(slacks) + len(surplus) + len(artificial)
    
    # Initialize Tableau Structure
    tableau = np.zeros((num_cons + 1, total_cols + 1))
    
    # Generate Dynamic Variable Names (x1, s1, a1...)
    var_names = [f"x{i+1}" for i in range(num_vars)]
    
    s_counter = 1
    for _ in range(len(slacks)): 
        var_names.append(f"s{s_counter}")
        s_counter += 1
    for _ in range(len(surplus)): 
        var_names.append(f"s{s_counter}")
        s_counter += 1
        
    for i in range(len(artificial)): 
        var_names.append(f"a{i+1}")
    
    # Map Column Indices
    col_slack = list(range(num_vars, num_vars + len(slacks)))
    col_surplus = list(range(num_vars + len(slacks), num_vars + len(slacks) + len(surplus)))
    col_art = list(range(num_vars + len(slacks) + len(surplus), total_cols))
    
    slack_k = 0
    surplus_k = 0
    art_k = 0
    
    basis = [0] * num_cons 
    
    # Construct the Initial Matrix (Filling A and b)
    for i in range(num_cons):
        tableau[i, :num_vars] = A[i]
        tableau[i, -1] = b[i]
        
        if signs[i] == "<=":
            idx = col_slack[slack_k]
            tableau[i, idx] = 1
            basis[i] = idx
            slack_k += 1
        elif signs[i] == ">=":
            s_idx = col_surplus[surplus_k]
            a_idx = col_art[art_k]
            tableau[i, s_idx] = -1
            tableau[i, a_idx] = 1
            basis[i] = a_idx
            surplus_k += 1
            art_k += 1
        elif signs[i] == "=":
            a_idx = col_art[art_k]
            tableau[i, a_idx] = 1
            basis[i] = a_idx
            art_k += 1



    # ---------------------------------------------------------
    # [ADAM'S PART]


    # Z-Row Initialization (Since it's Maximize, we negate c in the tableau)
    for j in range(num_vars):
        tableau[-1, j] = -c[j]

        
    # Big-M penalty application logic
    for idx in col_art:
        tableau[-1, idx] = M
        
    # Normalize Z-row (Remove M from basic columns)
    for i in range(num_cons):
        if basis[i] in col_art:
            tableau[-1, :] -= M * tableau[i, :]
            
    # Main Solver Loop
    iter_count = 0
    status = "Running"
    
    while iter_count < 100:
        
        df_cols = ["Basic Var"] + var_names + ["RHS"]
        df_data = []
        
        for r in range(num_cons):
            row_basic_var = var_names[basis[r]]
            row_vals = [row_basic_var] + list(tableau[r, :])
            df_data.append(row_vals)
        
        z_vals = ["Z"] + list(tableau[-1, :])
        df_data.append(z_vals)
        
        df = pd.DataFrame(df_data, columns=df_cols)
        iterations_data.append((iter_count, df))
        
        # Check Optimality Condition
        min_val = np.min(tableau[-1, :-1])
        if min_val >= -1e-5:
            status = "Optimal"
            break
            
        # Determine Pivot Column (Entering Var)
        pivot_col = np.argmin(tableau[-1, :-1])
        
        # Check Unboundedness
        if np.all(tableau[:-1, pivot_col] <= 1e-5):
            status = "Unbounded"
            break
            
        # Ratio Test (Leaving Var)
        ratios = []
        for i in range(num_cons):
            val = tableau[i, pivot_col]
            if val > 1e-5:
                ratios.append(tableau[i, -1] / val)
            else:
                ratios.append(float('inf'))
        
        min_ratio = min(ratios)
        if min_ratio == float('inf'):
            status = "Unbounded"
            break
            
        pivot_row = ratios.index(min_ratio)
        
        # Execute Pivot Operation (Gaussian Elimination)
        pivot_element = tableau[pivot_row, pivot_col]
        tableau[pivot_row, :] /= pivot_element
        
        for i in range(num_cons + 1):
            if i != pivot_row:
                factor = tableau[i, pivot_col]
                tableau[i, :] -= factor * tableau[pivot_row, :]
                
        basis[pivot_row] = pivot_col
        iter_count += 1
        
    # Infeasibility Check (Post-Optimization)
    if status == "Optimal":
        for i in range(num_cons):
            if basis[i] in col_art and tableau[i, -1] > 1e-4:
                status = "Infeasible"
    
    # Solution Extraction
    x_sol = np.zeros(num_vars)
    for i in range(num_cons):
        if basis[i] < num_vars:
            x_sol[basis[i]] = tableau[i, -1]
            
    final_z = tableau[-1, -1]
        
    return status, final_z, x_sol, iterations_data



# ---------------------------------------------------------
    # [IYAD'S PART 1]: Basic UI Setup & Sidebar

def main():
    
    
    st.set_page_config(page_title="OR Solver", layout="wide")
    st.title("Operations Research Optimizer")
    
    method = st.sidebar.radio(
        "Solution Method",
        ("Graphical Method", "Simplex Method", "Big-M Method", "Lagrange Multiplier")
    )


    # --- Simplex Method UI ---
    if method == "Simplex Method":
        st.header("Simplex Method (Maximize Only)")
        
        c1, c2 = st.columns(2)
        n_vars = c1.number_input("Variables", min_value=1, value=2, key="s_vars")
        n_cons = c2.number_input("Constraints", min_value=1, value=3, key="s_cons")
        
        st.divider()
        
        st.subheader("Objective Function Coefficients")
        cols = st.columns(n_vars)
        c_vals = []
        defaults_c = [3.0, 5.0] 
        for i in range(n_vars):
            val = defaults_c[i] if i < len(defaults_c) else 0.0
            c_vals.append(cols[i].number_input(f"x{i+1}", value=val, key=f"s_c{i}"))
            
        st.divider()
        
        st.subheader("Constraints")
        A_matrix = []
        b_vector = []
        signs = []
        
        def_A = [[1.0, 0.0], [0.0, 2.0], [3.0, 2.0]]
        def_b = [4.0, 12.0, 18.0]
        
        for i in range(n_cons):
            st.write(f"Constraint {i+1}")
            row_cols = st.columns(n_vars + 2)
            row_vals = []
            
            for j in range(n_vars):
                d_val = 0.0
                if i < len(def_A) and j < len(def_A[i]): d_val = def_A[i][j]
                row_vals.append(row_cols[j].number_input(f"x{j+1}", value=d_val, key=f"s_a{i}_{j}"))
            
            A_matrix.append(row_vals)
            sign = row_cols[n_vars].selectbox(f"Sign", ["<=", ">=", "="], index=0, key=f"s_sign_{i}", label_visibility="collapsed")
            signs.append(sign)
            
            d_rhs = def_b[i] if i < len(def_b) else 0.0
            b_vector.append(row_cols[n_vars+1].number_input(f"RHS", value=d_rhs, key=f"s_b_{i}", label_visibility="collapsed"))

        if st.button("Solve"):
            # Removed maximize=True
            status, z, x, history = simplex_algorithm(c_vals, np.array(A_matrix), np.array(b_vector), signs)
            
            st.subheader("Results")
            if status == "Optimal":
                c_res1, c_res2 = st.columns(2)
                c_res1.success(f"Status: {status}")
                c_res2.metric("Optimal Z", f"{z:.4f}")
                
                st.write("**Optimal Variables:**")
                res_df = pd.DataFrame([x], columns=[f"x{i+1}" for i in range(n_vars)])
                st.dataframe(res_df, hide_index=True)
            else:
                st.error(f"Status: {status}")
            
            st.subheader("Tableaus")
            for i, df in history:
                st.markdown(f"**Iteration {i}**")
                st.dataframe(df, use_container_width=True, hide_index=True)

    # --- Big-M Method UI ---
    elif method == "Big-M Method":
        st.header("Big-M Method (Maximize Only)")
        
        c1, c2 = st.columns(2)
        n_vars = c1.number_input("Variables", min_value=1, value=2, key="b_vars")
        n_cons = c2.number_input("Constraints", min_value=1, value=2, key="b_cons")
        
        st.divider()
        
        st.subheader("Objective Function Coefficients")
        cols = st.columns(n_vars)
        c_vals = []
        defaults_c = [2.0, 1.0] 
        for i in range(n_vars):
            val = defaults_c[i] if i < len(defaults_c) else 0.0
            c_vals.append(cols[i].number_input(f"x{i+1}", value=val, key=f"b_c{i}"))
            
        st.divider()
        
        st.subheader("Constraints")
        def_A = [[1.0, 1.0], [-1.0, 1.0]]
        def_b = [10.0, 2.0]
        def_signs = ["<=", ">="]
        
        A_matrix = []
        b_vector = []
        signs = []
        
        for i in range(n_cons):
            st.write(f"Constraint {i+1}")
            row_cols = st.columns(n_vars + 2)
            row_vals = []
            for j in range(n_vars):
                d_val = 0.0
                if i < len(def_A) and j < len(def_A[i]): d_val = def_A[i][j]
                row_vals.append(row_cols[j].number_input(f"x{j+1}", value=d_val, key=f"b_a{i}_{j}"))
            
            A_matrix.append(row_vals)
            
            s_idx = 0
            if i < len(def_signs):
                if def_signs[i] == ">=": s_idx = 1
                elif def_signs[i] == "=": s_idx = 2
            
            sign = row_cols[n_vars].selectbox("Sign", ["<=", ">=", "="], index=s_idx, key=f"b_sign_{i}", label_visibility="collapsed")
            signs.append(sign)
            
            d_rhs = def_b[i] if i < len(def_b) else 0.0
            b_vector.append(row_cols[n_vars+1].number_input("RHS", value=d_rhs, key=f"b_b_{i}", label_visibility="collapsed"))

        if st.button("Solve"):
            # Removed maximize=True
            status, z, x, history = simplex_algorithm(c_vals, np.array(A_matrix), np.array(b_vector), signs)
            
            st.subheader("Results")
            if status == "Optimal":
                c1, c2 = st.columns(2)
                c1.success(f"Status: {status}")
                c2.metric("Optimal Z", f"{z:.4f}")
                
                st.write("**Optimal Variables:**")
                res_df = pd.DataFrame([x], columns=[f"x{i+1}" for i in range(n_vars)])
                st.dataframe(res_df, hide_index=True)
            else:
                st.error(f"Status: {status}")
            
            st.subheader("Tableaus")
            for i, df in history:
                st.markdown(f"**Iteration {i}**")
                st.dataframe(df, use_container_width=True, hide_index=True)


    # ---------------------------------------------------------
    # [OMAR'S PART]
   

    # --- Graphical Method Logic ---
    elif method == "Graphical Method":
        st.header("Graphical Method")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Objective Function (Maximize)")
            c1 = st.number_input("x1 Coefficient", value=7.0, key="g_c1")
            c2 = st.number_input("x2 Coefficient", value=5.0, key="g_c2")
            
        with col2:
            st.subheader("Constraints")
            st.write("**Constraint 1**")
            a11 = st.number_input("x1", value=3.0, key="g_a11")
            a12 = st.number_input("x2", value=4.0, key="g_a12")
            b1 = st.number_input("RHS", value=2400.0, key="g_b1")
            
            st.write("**Constraint 2**")
            a21 = st.number_input("x1", value=2.0, key="g_a21")
            a22 = st.number_input("x2", value=1.0, key="g_a22")
            b2 = st.number_input("RHS", value=1000.0, key="g_b2")

        if st.button("Solve"):
            # Prepare Data
            A = [[a11, a12], [a21, a22]]
            b = [b1, b2]
            c = [c1, c2]
            
            # --- Matplotlib Logic (Complex Visualization) ---
            x_vals = np.linspace(0, max(b1, b2) if max(b1, b2) > 0 else 100, 200)
            fig, ax = plt.subplots()
            
            # Plot Constraint Lines
            if a12 != 0:
                y1 = (b1 - a11 * x_vals) / a12
                ax.plot(x_vals, y1, label=f"Con 1")
            else:
                ax.axvline(x=b1/a11, label=f"Con 1")
                
            if a22 != 0:
                y2 = (b2 - a21 * x_vals) / a22
                ax.plot(x_vals, y2, label=f"Con 2")
            else:
                ax.axvline(x=b2/a21, label=f"Con 2")
            
            # Shading Feasible Region
            if a12!=0 and a22!=0:
                y_feasible = np.minimum(y1, y2)
                y_feasible = np.maximum(y_feasible, 0)
                ax.fill_between(x_vals, 0, y_feasible, where=(y_feasible>=0) & (x_vals>=0), alpha=0.3, color='green')
            
            # Solve using Backend - Removed maximize=True
            signs = ["<=", "<="]
            stat, z, x_sol, _ = simplex_algorithm(c, np.array(A), np.array(b), signs)
            
            if stat == "Optimal":
                ax.plot(x_sol[0], x_sol[1], 'ro', markersize=10, label=f'Opt: ({x_sol[0]:.1f}, {x_sol[1]:.1f})')
                st.success(f"Optimal Solution: x1 = {x_sol[0]:.2f}, x2 = {x_sol[1]:.2f} | Z = {z:.2f}")
            
            ax.set_xlim(0, max(b1, b2))
            ax.set_ylim(0, max(b1, b2))
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)

    # --- Lagrange Multiplier UI ---
    elif method == "Lagrange Multiplier":
        st.header("Lagrange Multiplier")
        
        st.latex(r"Max \quad Z = c_1x_1 + c_2x_2")
        st.latex(r"Subject \ to: \quad x_1^2 + x_2^2 = R^2")
        
        st.divider()
        st.subheader("Parameters")
        
        col1, col2 = st.columns(2)
        with col1:
            lc1 = st.number_input("c1 (x1 Coeff)", value=1.0)
            lc2 = st.number_input("c2 (x2 Coeff)", value=2.0)
        with col2:
            R_sq = st.number_input("R^2 (Constraint RHS)", value=4.0)
            
        if st.button("Solve"):
            R = np.sqrt(R_sq)
            denom = 2 * R
            numer = np.sqrt(lc1**2 + lc2**2)
            lam_val = numer / denom
            
            lam2 = -lam_val
            x1_2 = -lc1 / (2 * lam2)
            x2_2 = -lc2 / (2 * lam2)
            z2 = lc1*x1_2 + lc2*x2_2
            
            st.success("Global Maximum")
            
            c_res1, c_res2, c_res3, c_res4 = st.columns(4)
            c_res1.metric("Lambda (λ)", f"{lam2:.4f}")
            c_res2.metric("x1", f"{x1_2:.4f}")
            c_res3.metric("x2", f"{x2_2:.4f}")
            c_res4.metric("Max Z", f"{z2:.4f}")

if __name__ == "__main__":
    main()