    with clean_tab:
        st.subheader("Columnas y valores")
        excluded = st.multiselect("Columnas que quieres excluir del resultado", result.columns)
        result = result.drop(columns=excluded)
        rename = {}
        for column in st.multiselect("Columnas que quieres renombrar", result.columns):
            rename[column] = st.text_input(f"Nuevo nombre para {column}", column, key=f"rename:{column}").strip()
        recode = st.multiselect("Columnas en las que quieres reemplazar un valor", result.columns)
        for column in recode:
            with st.expander(f"Reemplazar en {column}", expanded=True):
                left, right = st.columns(2)
                old = left.text_input("Valor actual", key=f"old:{column}").strip()
                new = right.text_input("Valor nuevo", key=f"new:{column}").strip()
                if old:
                    try:
                        if column in DATES:
                            old = pd.Timestamp(old)
                            new = pd.Timestamp(new) if new else pd.NaT
                        elif pd.api.types.is_numeric_dtype(result[column]):
                            old = float(old.replace(",", "."))
                            new = float(new.replace(",", ".")) if new else pd.NA
                        else:
                            new = new or pd.NA
                        matches = result[column].eq(old).fillna(False)
                        result.loc[matches, column] = new
                        record("Valores reemplazados", int(matches.sum()), column)
                    except (ValueError, TypeError, OverflowError):
                        st.warning(f"{column}: el reemplazo debe respetar el tipo de la columna.")

        st.subheader("Atípicos")
        st.caption("Selecciona las variables que quieres revisar. Para ítems de escala, puedes comprobar el rango de 1 a 5.")
        numeric = list(result.select_dtypes(include="number").columns)
        for column in st.multiselect("Variables para revisar atípicos", numeric):
            with st.expander(column, expanded=True):
                method = st.selectbox("Método", ["Límites manuales", "IQR"], key=f"method:{column}")
                action = st.selectbox("Acción", ["Solo contar", "Recortar a los límites", "Convertir en faltante"], key=f"action:{column}")
                params = {}
                if method == "IQR":
                    params["factor"] = st.number_input("Multiplicador del IQR", 0.1, 20.0, 1.5, step=0.1, key=f"factor:{column}")
                else:
                    observed = result[column].dropna()
                    lo, hi = (1.0, 5.0) if column in ITEMS else (
                        (float(observed.min()), float(observed.max())) if not observed.empty else (0.0, 1.0)
                    )
                    left, right = st.columns(2)
                    params["lower"] = left.number_input("Límite inferior", value=lo, key=f"lower:{column}")
                    params["upper"] = right.number_input("Límite superior", value=hi, key=f"upper:{column}")
                try:
                    result[column], count, lower, upper = adjust(result[column], method, action, **params)
                    if lower is None:
                        st.info("IQR no calculable con menos de cuatro datos válidos o con rango intercuartílico cero.")
                    else:
                        st.caption(f"{count} fuera del intervalo [{lower:g}, {upper:g}].")
                        record("Atípicos detectados", count, column, f"{method} · {action} · [{lower:g}, {upper:g}]")
                except ValueError as error:
                    st.warning(str(error))

        st.subheader("Imputación")
        st.caption("Se aplica después del ajuste de atípicos. La moda conserva categorías y niveles observados.")
        candidates = [col for col in result if col not in DATES + PRIVATE and result[col].isna().any()]
        for column in st.multiselect("Columnas con faltantes que quieres imputar", candidates):
            with st.expander(column, expanded=True):
                choices = ["Moda", "Valor fijo"]
                if column in numeric:
                    choices += ["Mediana", "Media"]
                method = st.selectbox("Método de imputación", choices, key=f"impute:{column}")
                value = None
                if method == "Valor fijo":
                    if column in numeric:
                        value = st.number_input("Valor de imputación", value=1.0 if column in ITEMS else 0.0, key=f"fixed:{column}")
                    else:
                        value = st.text_input("Valor de imputación", key=f"fixed:{column}").strip()
                        if not value:
                            st.caption("Ingresa un valor para aplicar la imputación.")
                            continue
                result[column], count = impute(result[column], method, value)
                if not count:
                    st.caption("La columna no tiene valores observados para calcular este método.")
                record("Faltantes imputados", count, column, method)
        proposed = [rename.get(col, col) for col in result]
        if all(proposed) and len(set(proposed)) == len(proposed):
            result = result.rename(columns=rename)
        else:
            st.warning("Usa nombres únicos y no vacíos para aplicar los cambios de encabezado.")
            rename = {}

    with eda_tab:
        explore(reference, result, {**labels, **{new: labels[old] for old, new in rename.items()}})
    with export_tab:
        left, middle, right = st.columns(3)
        left.metric("Respuestas cargadas", len(raw))
        middle.metric("Respuestas procesadas", len(result), delta=len(result) - len(raw))
        right.metric("Columnas del resultado", len(result.columns))
        st.subheader("Calidad por columna")
        report = pd.DataFrame([
            {"Columna original": col, "Columna final": rename.get(col, col),
             "Faltantes originales": int(reference[col].isna().sum()),
             "Faltantes finales": int(result[rename.get(col, col)].isna().sum())}
            for col in reference if col not in excluded
        ])
        st.caption("Los faltantes originales se cuentan tras la tipificación y antes de filtrar filas.")
        st.dataframe(report, hide_index=True)
        if audit:
            st.subheader("Registro de cambios")
            st.dataframe(pd.DataFrame(audit), hide_index=True)
        st.subheader("Vista previa")
        st.dataframe(result.head(100), hide_index=True)
        if len(result.columns):
            st.download_button("Descargar CSV procesado", result.to_csv(index=False).encode("utf-8-sig"),
                               file_name="cif23_procesado.csv", mime="text/csv")
        if audit:
            st.download_button("Descargar registro de cambios", pd.DataFrame(audit).to_csv(index=False).encode("utf-8-sig"),
                               file_name="cif23_cambios.csv", mime="text/csv")
    with st.expander("Diccionario de variables"):
        st.dataframe(pd.DataFrame({"Variable": list(reference),
                                  "Etiqueta del cuestionario": [labels[col] for col in reference]}), hide_index=True)


if __name__ == "__main__":
    main()
