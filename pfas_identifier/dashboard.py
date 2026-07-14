#!/usr/bin/env python3
"""Streamlit Dashboard for PFAS identification from 19F-NMR spectra.

Ensures wide layout, light theme, high-resolution downsampling, and
strict ASCII compatibility for Windows CLI environments (no emojis or non-ASCII characters).
"""

from __future__ import annotations

import os
import json
import logging
import tempfile
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# Import project modules
from pfas_identifier.adapters.csv_parser import NineteenFNmrCsvParser
from pfas_identifier.adapters.find_peaks_detector import FindPeaksDetector
from pfas_identifier.adapters.simple_repository import JsonSpectraRepository
from pfas_identifier.adapters.euclidean_matcher import EuclideanPeakMatcher
from pfas_identifier.use_cases.identify_sample import IdentifySample
from pfas_identifier.domain.models import Peak, Compound
from pfas_identifier.domain.enums import MatchStatus

# Configure page layout and style
st.set_page_config(
    page_title="PFAS 19F-NMR Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load reference database with caching
@st.cache_data
def get_cached_compounds(db_path: str) -> List[Compound]:
    """Load reference compounds from database JSON file with Streamlit caching."""
    if not os.path.exists(db_path):
        return []
    try:
        repository = JsonSpectraRepository()
        return repository.load(db_path)
    except Exception as e:
        # Fallback raw parsing or simple log without non-ASCII
        logging.error(f"Error loading database: {str(e)}")
        return []

# Helper: Parse uploaded file using NineteenFNmrCsvParser
def parse_uploaded_file(uploaded_file) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str], Optional[str]]:
    """Save Streamlit uploaded file into a workspace temporary file and parse it.

    Returns:
        Tuple of (ppm, intensity, smiles, error_message)
    """
    temp_dir = ".temp"
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, f"upload_{uploaded_file.name}")
    try:
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        parser = NineteenFNmrCsvParser()
        ppm, intensity, smiles = parser.parse(temp_path)
        return ppm, intensity, smiles, None
    except Exception as e:
        return None, None, None, str(e)
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

# Helper: Downsampling for Plotly visualization
def downsample_spectrum(ppm: np.ndarray, intensity: np.ndarray, max_points: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
    """Downsample NMR spectrum systematically if it has too many data points."""
    if len(ppm) <= max_points:
        return ppm, intensity
    step = len(ppm) // max_points
    return ppm[::step], intensity[::step]

# Helper: Normalize peaks to 100 max intensity for side-by-side comparison
def normalize_peaks(peaks: List[Peak]) -> List[Peak]:
    """Normalize peak intensities to a scale of 0 to 100."""
    if not peaks:
        return []
    max_int = max(p.intensity for p in peaks)
    if max_int == 0:
        return peaks
    return [
        Peak(ppm=p.ppm, intensity=(p.intensity / max_int) * 100.0, integral=p.integral, width=p.width)
        for p in peaks
    ]

# Helper: Create disconnected line spikes for Plotly trace
def make_spike_trace(peaks: List[Peak], name: str, color: str) -> go.Scatter:
    """Create a fast, efficient single trace for vertical peak spikes."""
    x = []
    y = []
    for p in peaks:
        x.extend([p.ppm, p.ppm, None])
        y.extend([0.0, p.intensity, None])
    return go.Scatter(
        x=x,
        y=y,
        mode="lines",
        name=name,
        line=dict(color=color, width=2)
    )

def make_spike_markers(peaks: List[Peak], name: str, color: str) -> go.Scatter:
    """Create markers at the top of vertical peaks with hover info."""
    x = [p.ppm for p in peaks]
    y = [p.intensity for p in peaks]
    hovertext = [
        f"ppm: {p.ppm:.3f}<br>Intensidad rel: {p.intensity:.1f}%<br>Integral: {p.integral:.1f}"
        for p in peaks
    ]
    return go.Scatter(
        x=x,
        y=y,
        mode="markers",
        name=f"{name} (Marcadores)",
        marker=dict(color=color, size=6),
        hoverinfo="text",
        hovertext=hovertext
    )

# App Navigation
st.sidebar.title("Navegacion")
page = st.sidebar.radio(
    "Seleccione una pantalla:",
    ["Identificar", "Explorar DB", "Comparar", "Acerca de"]
)

DATABASE_FILE = "pfas_db.json"
compounds_list = get_cached_compounds(DATABASE_FILE)

# Main Application Logic
if page == "Identificar":
    st.title("Identificar Muestra PFAS")
    st.write("Cargue un archivo CSV tab-separado (ppm e intensidad) para realizar la deteccion de picos e identificacion de compuestos.")

    # Expander with advanced parameters
    with st.expander("Parametros avanzados de deteccion"):
        min_height_factor = st.slider("Multiplicador de altura minima (factor ruido)", 2.0, 20.0, 8.0, 0.5)
        min_prominence_factor = st.slider("Multiplicador de prominencia minima (factor ruido)", 2.0, 20.0, 5.0, 0.5)
        tolerance_ppm = st.slider("Tolerancia de emparejamiento (ppm)", 0.05, 1.0, 0.3, 0.05)
        top_n = st.slider("Numero de coincidencias a retornar (Top N)", 1, 10, 5, 1)

    uploaded_file = st.file_uploader("Cargar espectro (CSV / TSV / TXT)", type=["csv", "tsv", "txt"])

    if uploaded_file is not None:
        # Load and parse file
        ppm, intensity, smiles, err = parse_uploaded_file(uploaded_file)
        
        if err:
            st.error(f"Error al analizar el archivo: {err}")
        elif ppm is not None and intensity is not None:
            st.success(f"Archivo analizado correctamente: {uploaded_file.name} ({len(ppm)} puntos de datos)")
            if smiles:
                st.write(f"SMILES en cabecera: {smiles}")

            # Identificar button
            if st.button("Identificar Muestra"):
                # Detección de picos en la consulta
                detector = FindPeaksDetector(
                    min_height_factor=min_height_factor,
                    min_prominence_factor=min_prominence_factor
                )
                query_peaks = detector.detect(ppm, intensity)

                if not query_peaks:
                    st.warning("No se detectaron picos en la muestra con los parametros actuales. Intente reducir los multiplicadores de altura o prominencia.")
                else:
                    st.subheader(f"Deteccion: {len(query_peaks)} picos encontrados")
                    
                    # 1. Grafico de espectro de la muestra
                    ppm_ds, intensity_ds = downsample_spectrum(ppm, intensity, max_points=10000)
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=ppm_ds,
                        y=intensity_ds,
                        mode="lines",
                        name="Traza Espectral",
                        line=dict(color="#1f77b4", width=1.5)
                    ))
                    
                    # Picos
                    fig.add_trace(go.Scatter(
                        x=[p.ppm for p in query_peaks],
                        y=[p.intensity for p in query_peaks],
                        mode="markers",
                        name="Picos Detectados",
                        marker=dict(color="#d62728", size=8, symbol="x")
                    ))
                    
                    fig.update_layout(
                        title="Espectro RMN 19F de la Muestra (Downsampled)",
                        xaxis_title="Desplazamiento Quimico (ppm)",
                        yaxis_title="Intensidad",
                        xaxis=dict(autorange="reversed"),
                        template="plotly_white",
                        height=450
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # 2. Identificación contra la DB
                    repository = JsonSpectraRepository()
                    matcher = EuclideanPeakMatcher(tolerance_ppm=tolerance_ppm)
                    identifier = IdentifySample(
                        repository=repository,
                        detector=detector,
                        matcher=matcher,
                        top_n=top_n
                    )

                    results = identifier.execute(query_peaks, DATABASE_FILE)

                    if not results:
                        st.warning("No se encontraron coincidencias significativas en la base de datos.")
                    else:
                        st.subheader("Resultados del emparejamiento (Top 5)")
                        
                        # Loop through results
                        for idx, res in enumerate(results, 1):
                            comp = res.compound
                            col1, col2 = st.columns([1, 2])
                            
                            with col1:
                                st.markdown(f"### {idx}. {comp.name}")
                                st.write(f"**Categoria:** {comp.category}")
                                st.write(f"**SMILES:** `{comp.smiles or 'N/A'}`")
                                st.write(f"**Picos coincidentes:** {res.matched_peaks} de {res.query_peaks} (Ref: {res.reference_peaks})")
                                st.write(f"**Estado:** {res.status.value}")
                                
                                # Score rendering using progress bar
                                st.write(f"**Score:** {res.score:.3f}")
                                st.progress(float(res.score))
                            
                            with col2:
                                # Gráfico comparativo de picos (query vs reference)
                                q_norm = normalize_peaks(query_peaks)
                                r_norm = normalize_peaks(comp.reference_spectrum.peaks)
                                
                                fig_comp = go.Figure()
                                # Query peaks
                                fig_comp.add_trace(make_spike_trace(q_norm, "Muestra (Query)", "#1f77b4"))
                                fig_comp.add_trace(make_spike_markers(q_norm, "Muestra (Query)", "#1f77b4"))
                                # Reference peaks
                                fig_comp.add_trace(make_spike_trace(r_norm, f"Referencia ({comp.name})", "#ff7f0e"))
                                fig_comp.add_trace(make_spike_markers(r_norm, f"Referencia ({comp.name})", "#ff7f0e"))
                                
                                fig_comp.update_layout(
                                    title=f"Comparacion de Picos: Muestra vs {comp.name}",
                                    xaxis_title="Desplazamiento Quimico (ppm)",
                                    yaxis_title="Intensidad Relativa (%)",
                                    xaxis=dict(autorange="reversed"),
                                    template="plotly_white",
                                    height=300,
                                    margin=dict(l=20, r=20, t=40, b=20)
                                )
                                st.plotly_chart(fig_comp, use_container_width=True)
                            
                            st.markdown("---")

elif page == "Explorar DB":
    st.title("Explorar Base de Datos de PFAS")
    
    if not compounds_list:
        st.error("No se encontraron compuestos en la base de datos o el archivo no existe.")
    else:
        # Category list extraction
        categories = sorted(list(set(c.category for c in compounds_list)))
        category_options = ["Todas"] + categories
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Filtros")
            selected_cat = st.selectbox("Filtrar por Categoria:", category_options)
            search_query = st.text_input("Buscar compuesto (Nombre o SMILES):").strip().lower()
            
            # Apply filters
            filtered_compounds = compounds_list
            if selected_cat != "Todas":
                filtered_compounds = [c for c in filtered_compounds if c.category == selected_cat]
            if search_query:
                filtered_compounds = [
                    c for c in filtered_compounds 
                    if search_query in c.name.lower() or search_query in c.smiles.lower()
                ]
            
            st.write(f"Mostrando {len(filtered_compounds)} compuestos.")
            
            # Compound list for selection
            comp_names = [c.name for c in filtered_compounds]
            if comp_names:
                selected_comp_name = st.selectbox("Seleccione un compuesto para ver detalles:", comp_names)
                selected_comp = next(c for c in filtered_compounds if c.name == selected_comp_name)
            else:
                selected_comp = None
                st.write("No se encontraron compuestos con los criterios de busqueda.")

            # Category distribution Pie Chart
            st.write("")
            st.subheader("Distribucion por Categorias")
            cat_counts = {}
            for c in compounds_list:
                cat_counts[c.category] = cat_counts.get(c.category, 0) + 1
            
            df_pie = pd.DataFrame({
                "Categoria": list(cat_counts.keys()),
                "Cantidad": list(cat_counts.values())
            })
            
            fig_pie = px.pie(
                df_pie, 
                values="Cantidad", 
                names="Categoria",
                title="Composicion de la Base de Datos",
                template="plotly_white"
            )
            fig_pie.update_layout(margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            if selected_comp:
                st.subheader(f"Detalle del Compuesto: {selected_comp.name}")
                st.write(f"**Categoria:** {selected_comp.category}")
                st.write(f"**SMILES:** `{selected_comp.smiles or 'N/A'}`")
                st.write(f"**Archivo de origen:** `{selected_comp.reference_spectrum.source_file}`")
                st.write(f"**Numero de picos:** {len(selected_comp.reference_spectrum.peaks)}")
                
                # Show peak table
                peaks_data = []
                for p in selected_comp.reference_spectrum.peaks:
                    peaks_data.append({
                        "Desplazamiento (ppm)": p.ppm,
                        "Intensidad": p.intensity,
                        "Integral": p.integral,
                        "Ancho": p.width
                    })
                
                df_peaks = pd.DataFrame(peaks_data)
                
                # Sort peaks by ppm descending
                df_peaks = df_peaks.sort_values(by="Desplazamiento (ppm)", ascending=False).reset_index(drop=True)
                
                st.write("**Lista de picos:**")
                st.dataframe(df_peaks, use_container_width=True)

                # Reference peaks visualization
                st.write("**Espectro de Referencia (Picos):**")
                norm_ref_peaks = normalize_peaks(selected_comp.reference_spectrum.peaks)
                
                fig_ref = go.Figure()
                fig_ref.add_trace(make_spike_trace(norm_ref_peaks, selected_comp.name, "#ff7f0e"))
                fig_ref.add_trace(make_spike_markers(norm_ref_peaks, selected_comp.name, "#ff7f0e"))
                
                fig_ref.update_layout(
                    title=f"Picos de referencia para {selected_comp.name}",
                    xaxis_title="Desplazamiento Quimico (ppm)",
                    yaxis_title="Intensidad Relativa (%)",
                    xaxis=dict(autorange="reversed"),
                    template="plotly_white",
                    height=350,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
                st.plotly_chart(fig_ref, use_container_width=True)

elif page == "Comparar":
    st.title("Comparar Compuestos de Referencia")
    
    if not compounds_list or len(compounds_list) < 2:
        st.error("Se necesitan al menos 2 compuestos en la base de datos para realizar comparaciones.")
    else:
        st.write("Seleccione dos compuestos para comparar sus posiciones de pico y calcular el score de similitud.")
        
        all_names = sorted([c.name for c in compounds_list])
        
        col1, col2 = st.columns(2)
        with col1:
            comp_a_name = st.selectbox("Compuesto A (Query):", all_names, index=0)
        with col2:
            comp_b_name = st.selectbox("Compuesto B (Reference):", all_names, index=min(1, len(all_names)-1))
            
        if st.button("Comparar Compuestos"):
            comp_a = next(c for c in compounds_list if c.name == comp_a_name)
            comp_b = next(c for c in compounds_list if c.name == comp_b_name)
            
            # Match comp_a's peaks as query and comp_b's peaks as reference
            matcher = EuclideanPeakMatcher(tolerance_ppm=0.3)
            score = matcher.match(
                comp_a.reference_spectrum.peaks, 
                comp_b.reference_spectrum.peaks
            )
            
            # Count matched peaks manually
            # We can count using the same logic or calling an helper
            matched_count = 0
            used_indices = set()
            for pa in comp_a.reference_spectrum.peaks:
                for idx, pb in enumerate(comp_b.reference_spectrum.peaks):
                    if idx not in used_indices and abs(pa.ppm - pb.ppm) <= 0.3:
                        matched_count += 1
                        used_indices.add(idx)
                        break
            
            # Metrics
            col_m1, col_m2, col_m3 = st.columns(3)
            with col_m1:
                st.metric("Score de Similitud (0-1)", f"{score:.3f}")
            with col_m2:
                st.metric(f"Picos en {comp_a_name}", len(comp_a.reference_spectrum.peaks))
            with col_m3:
                st.metric(f"Picos en {comp_b_name}", len(comp_b.reference_spectrum.peaks))
                
            st.write(f"**Coincidencias de picos (tolerancia 0.3 ppm):** {matched_count} emparejamientos encontrados.")
            st.progress(float(score))
            
            # Plot peaks overlay
            a_norm = normalize_peaks(comp_a.reference_spectrum.peaks)
            b_norm = normalize_peaks(comp_b.reference_spectrum.peaks)
            
            fig_compare = go.Figure()
            # Compound A
            fig_compare.add_trace(make_spike_trace(a_norm, comp_a_name, "#1f77b4"))
            fig_compare.add_trace(make_spike_markers(a_norm, comp_a_name, "#1f77b4"))
            # Compound B
            fig_compare.add_trace(make_spike_trace(b_norm, comp_b_name, "#ff7f0e"))
            fig_compare.add_trace(make_spike_markers(b_norm, comp_b_name, "#ff7f0e"))
            
            fig_compare.update_layout(
                title=f"Superposicion de Picos: {comp_a_name} vs {comp_b_name}",
                xaxis_title="Desplazamiento Quimico (ppm)",
                yaxis_title="Intensidad Relativa (%)",
                xaxis=dict(autorange="reversed"),
                template="plotly_white",
                height=400,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig_compare, use_container_width=True)

elif page == "Acerca de":
    st.title("Acerca del Proyecto")
    st.write("Este dashboard permite la identificacion e investigacion de sustancias PFAS (sustancias perfluoroalquiladas y polifluoroalquiladas) a partir de espectros de RMN 19F (Resonancia Magnetica Nuclear de Fluor-19).")
    
    st.subheader("Estadisticas de la Base de Datos")
    
    if not compounds_list:
        st.write("La base de datos esta vacia o no se ha podido cargar.")
    else:
        total_compounds = len(compounds_list)
        total_peaks = sum(len(c.reference_spectrum.peaks) for c in compounds_list)
        avg_peaks = total_peaks / total_compounds
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total de compuestos indexados", total_compounds)
        with col2:
            st.metric("Total de picos registrados", total_peaks)
        with col3:
            st.metric("Promedio de picos por compuesto", f"{avg_peaks:.1f}")
            
        # Category breakdown
        cat_counts = {}
        for c in compounds_list:
            cat_counts[c.category] = cat_counts.get(c.category, 0) + 1
            
        st.write("")
        st.subheader("Compuestos por Categoria")
        
        df_stats = pd.DataFrame({
            "Categoria": list(cat_counts.keys()),
            "Compuestos": list(cat_counts.values())
        }).sort_values(by="Compuestos", ascending=False).reset_index(drop=True)
        
        st.table(df_stats)
        
    st.subheader("Informacion General")
    st.markdown("""
    - **Metodo de Identificacion:** Se basa en la comparacion del espectro de la muestra con las referencias usando un algoritmo de emparejamiento Euclidiano.
    - **Tolerancia ppm:** Tolerancia maxima en ppm para emparejar picos (por defecto 0.3 ppm).
    - **Downsampling:** Para evitar bloqueos del navegador con espectros masivos (mas de 10k puntos), se aplica un downsampling lineal sistematico al graficar la traza espectral de la muestra.
    - **Desplazamiento Quimico (ppm):** El eje X esta invertido de acuerdo con la convencion tradicional de RMN (de derecha a izquierda valores decrecientes).
    """)
