import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.spatial.distance import cdist, euclidean
import numpy as np

# Page Config
st.set_page_config(page_title="NBA Archetype Scout 2.0", layout="wide", page_icon="🏀")

#Loading data
@st.cache_data
def load_data():
    df = pd.read_csv('NBA_Player_Archetypes_Enhanced.csv')
    #PLAYER_NAME as index for easier lookup
    df.set_index('PLAYER_NAME', inplace=True)
    return df

df = load_data()

position_groups = ['Guard', 'Forward', 'Center', 'Forward-Guard', 'Forward-Center']


#Define Feature Groups
RAW_FEATURES = [
    'USG_PCT', 'AST_PCT', 'AST_TO', 'AST_VS_USAGE',  # Playmaking & Usage
    'TS_PCT', 'F3A_FREQ', 'FTA_RATE',                # Scoring Profile
    'OREB_PCT', 'DREB_PCT',                          # Rebounding
    'STL_PCT_CALC', 'DEFENSIVE_ACTIVITY', 'RIM_ACTIVITY',  # Defense & Interior
    'NET_RATING', 'PACE'                             # Impact & Context
]

# Categories for radar charts (key features)
RADAR_FEATURES = [
    'USG_PCT', 'TS_PCT', 'AST_PCT', 'AST_VS_USAGE',
    'F3A_FREQ', 'FTA_RATE', 'OREB_PCT', 'DREB_PCT',
    'STL_PCT_CALC', 'RIM_ACTIVITY', 'DEFENSIVE_ACTIVITY',
    'NET_RATING', 'PACE'
]

# Z-score versions for normalized comparisons
Z_FEATURES = [f"{f}_Z" for f in RAW_FEATURES]
RADAR_Z_FEATURES = [f"{f}_Z" for f in RADAR_FEATURES]

# Calculate average Z-score profile for each position
position_profiles = {}
for pos in position_groups:
    if pos in df['TRADITIONAL_POSITION'].unique():
        pos_df = df[df['TRADITIONAL_POSITION'] == pos]
        position_profiles[pos] = pos_df[Z_FEATURES].mean().values
        print(f"✅ Loaded profile for {pos}: {len(pos_df)} players")
    else:
        print(f"⚠️ No players found for position: {pos}")

#Archetype Definitions & Groupings
ARCHETYPE_GROUPS = {
    "Playmakers": [
        "Pure Playmaker / Offensive Connector",
        "Efficient Game Manager / Table-Setter",
        "Heliocentric Superstar / Offensive Engine"
    ],
    "Scoring Threats": [
        "Three-Level Scoring Wing",
        "Movement Shooter / Floor Spacer",
        "Scoring Forward / Secondary Creator",
        "Developmental / Low-Efficiency Scorer"
    ],
    "Defensive Specialists": [
        "Perimeter Disruptor / Defensive Specialist",
        "Two-Way Role Player / Winning Glue Guy"
    ],
    "Bigs & Interior": [
        "Interior-Dominant All-Around Star",
        "Two-Way Unicorn Big (Rim + Spacing)",
        "Vertical Lob Threat / PnR Finisher",
        "Traditional Glass-Cleaning Center",
        "Energy Rebounder / Rim Protector",
        "Transition Big / Pace Pusher"
    ]
}

#Helper Functions
def normalize_for_radar(player_values, feature_list):
    """Normalize player values to 0-1 scale across the league for radar charts."""
    normalized = []
    for i, feat in enumerate(feature_list):
        min_val = df[feat].min()
        max_val = df[feat].max()
        if max_val - min_val > 0:
            norm_val = (player_values[i] - min_val) / (max_val - min_val)
        else:
            norm_val = 0.5
        normalized.append(norm_val)
    return normalized

def get_player_radar_data(player_name, use_z_scores=True):
    """Get radar chart data for a player."""
    if use_z_scores:
        features = RADAR_Z_FEATURES
        # Z-scores already centered at 0, scale to 0-1 for radar
        values = df.loc[player_name, features].values.tolist()
        # Map Z-scores (-3 to +3) to 0-1 scale
        normalized = [(v + 3) / 6 for v in values]
    else:
        features = RADAR_FEATURES
        values = df.loc[player_name, features].values.tolist()
        normalized = normalize_for_radar(values, features)
    return features, normalized

def get_cluster_radar_data(cluster_id, use_z_scores=True):
    """Get radar chart data for a cluster average."""
    cluster_df = df[df['cluster'] == cluster_id]
    if use_z_scores:
        features = RADAR_Z_FEATURES
        values = cluster_df[features].mean().values.tolist()
        normalized = [(v + 3) / 6 for v in values]
    else:
        features = RADAR_FEATURES
        values = cluster_df[features].mean().values.tolist()
        normalized = normalize_for_radar(values, features)
    return features, normalized

#Sidebar Navigation
st.sidebar.title("🏀 NBA Archetype Scout 2.0")
st.sidebar.markdown("---")
app_mode = st.sidebar.selectbox(
    "Choose a tool:",
    ["🔍 Player Search", "🎯 Similarity Finder", "📊 Roster Builder", "📈 Cluster Analysis", "📊 Feature Importance"]
)

# Show dataset info in sidebar
st.sidebar.markdown("---")
st.sidebar.markdown(f"**📊 Dataset Info**")
st.sidebar.markdown(f"- {len(df)} Players")
st.sidebar.markdown(f"- 15 Archetypes")
st.sidebar.markdown(f"- 14 Performance Features")

# TOOL 1: PLAYER SEARCH
if app_mode == "🔍 Player Search":
    st.title("🔍 Player Profile Look-up")
    
    # Player selection
    player_list = sorted(df.index.tolist())
    default_idx = player_list.index("LeBron James") if "LeBron James" in player_list else 0
    player = st.selectbox("Select a player:", player_list, index=default_idx)
    
    player_data = df.loc[player]
    player_id = player_data['PLAYER_ID']
    archetype = player_data['archetype']
    cluster_id = int(player_data['cluster'])
    
        # --- Player Image Header ---
    col1, col2 = st.columns([1, 3])
    with col1:
        # Construct the NBA headshot URL
        image_url = f"https://cdn.nba.com/headshots/nba/latest/260x190/{player_id}.png"
        st.image(image_url, width=200)
    with col2:
        st.header(player)
        st.markdown(f"**Archetype:** {archetype}")
        st.markdown(f"**Cluster:** #{cluster_id}")
    # --- End of Player Image Header ---
    
    st.markdown("---")
    
    # Header with archetype
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.header(player)
    with col2:
        st.metric("Archetype", archetype)
    with col3:
        st.metric("Cluster", f"#{cluster_id}")
    
    st.markdown("---")
    
    # Two columns: Stats table + Radar chart
    left_col, right_col = st.columns([1, 1.5])
    
    with left_col:
        st.subheader("📋 Raw Statistics")
        # Display key stats in a nice format
        stats_display = player_data[RAW_FEATURES].to_frame(name="Value")
        stats_display.index = [f.replace('_', ' ').replace('PCT', '%').replace('RATE', ' Rate') 
                               for f in stats_display.index]
        st.dataframe(stats_display, use_container_width=True)
        
        st.subheader("📊 vs League Average")
        # Show Z-scores as a bar chart
        z_scores = player_data[Z_FEATURES].values
        fig_z = px.bar(
            x=[f.replace('_Z', '').replace('_', ' ') for f in Z_FEATURES],
            y=z_scores,
            title="Z-Scores (How many standard deviations above/below average)",
            color=z_scores,
            color_continuous_scale='RdBu',
            color_continuous_midpoint=0
        )
        fig_z.update_layout(height=300, showlegend=False)
        st.plotly_chart(fig_z, use_container_width=True)
    
    with right_col:
        st.subheader(f"🎯 {player} vs {archetype} Average")
        
        # Radar chart comparing player to their cluster
        features, player_norm = get_player_radar_data(player, use_z_scores=True)
        _, cluster_norm = get_cluster_radar_data(cluster_id, use_z_scores=True)
        
        # Clean feature names for display
        display_features = [f.replace('_Z', '').replace('_', ' ') for f in features]
        
        fig_radar = go.Figure()
        
        fig_radar.add_trace(go.Scatterpolar(
            r=player_norm + [player_norm[0]],
            theta=display_features + [display_features[0]],
            fill='toself',
            name=player,
            line_color='teal',
            line_width=2
        ))
        
        fig_radar.add_trace(go.Scatterpolar(
            r=cluster_norm + [cluster_norm[0]],
            theta=display_features + [display_features[0]],
            fill='toself',
            name=f"{archetype} (Avg)",
            line_color='gray',
            line_width=2,
            opacity=0.5
        ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1], showticklabels=False)
            ),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.2),
            height=500,
            margin=dict(t=50, b=80)
        )
        
        st.plotly_chart(fig_radar, use_container_width=True)
        
    if 'TRADITIONAL_POSITION' in df.columns:
        st.markdown("---")
        st.subheader("📍 Traditional Position Analysis")
        
        player_data = df.loc[player]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Labeled Position", player_data.get('TRADITIONAL_POSITION', 'N/A'))
        with col2:
            st.metric("Statistically Closest", player_data.get('closest_position', 'N/A'))
        with col3:
            fit = player_data.get('position_fit_score', 0)
            if pd.notna(fit):
                st.metric("Position Fit Score", f"{fit:.1%}")
        
        # Show mismatch insight
        if player_data.get('position_mismatch', False):
            st.info(f"💡 **Insight:** {player} is labeled as a **{player_data['TRADITIONAL_POSITION']}** but statistically fits better as a **{player_data['closest_position']}**. This demonstrates why traditional positions are insufficient for modern NBA analysis.")
        
    # ============================================================================
    # NEW SECTION: Position vs Archetype Comparison
    # ============================================================================

    st.markdown("---")
    st.subheader("🎯 Position vs. Archetype: Which Model Fits Better?")

    player_data = df.loc[player]
    player_archetype = player_data['archetype']
    player_cluster = int(player_data['cluster'])
    labeled_position = player_data.get('TRADITIONAL_POSITION', 'Unknown')

    # Get the three profiles for comparison
    features, player_norm = get_player_radar_data(player, use_z_scores=True)
    _, archetype_norm = get_cluster_radar_data(player_cluster, use_z_scores=True)

    # Get position average (if available)
    if labeled_position in position_profiles:
        position_avg_z = position_profiles[labeled_position]
        position_norm = [(v + 3) / 6 for v in position_avg_z]
    else:
        position_norm = [0.5] * len(features)  # Fallback to league average

    # Clean display names
    display_features = [f.replace('_Z', '').replace('_', ' ') for f in features]

    # Calculate fit scores for comparison
    archetype_center = df[df['cluster'] == player_cluster][Z_FEATURES].mean().values
    dist_to_archetype = euclidean(player_data[Z_FEATURES].values, archetype_center)
    archetype_fit = 1 / (1 + dist_to_archetype)

    if labeled_position in position_profiles:
        dist_to_position = euclidean(player_data[Z_FEATURES].values, position_profiles[labeled_position])
        position_fit = 1 / (1 + dist_to_position)
    else:
        position_fit = 0

    # Create comparison radar chart
    fig_compare = go.Figure()

    # Player profile
    fig_compare.add_trace(go.Scatterpolar(
        r=player_norm + [player_norm[0]],
        theta=display_features + [display_features[0]],
        fill='toself',
        name=f"{player}",
        line_color='teal',
        line_width=3
    ))

    # Position average (traditional model)
    fig_compare.add_trace(go.Scatterpolar(
        r=position_norm + [position_norm[0]],
        theta=display_features + [display_features[0]],
        fill='toself',
        name=f"'{labeled_position}' Position Average",
        line_color='gray',
        line_width=2,
        opacity=0.5
    ))

    # Archetype average (your model)
    fig_compare.add_trace(go.Scatterpolar(
        r=archetype_norm + [archetype_norm[0]],
        theta=display_features + [display_features[0]],
        fill='toself',
        name=f"'{player_archetype}' Archetype",
        line_color='orange',
        line_width=2,
        opacity=0.6
    ))

    fig_compare.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], showticklabels=False)
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
        height=550,
        margin=dict(t=50, b=120),
        title=f"Comparing {player}: Traditional Position vs. Data-Driven Archetype"
    )

    st.plotly_chart(fig_compare, use_container_width=True)

    # Fit comparison metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            f"Fit to '{labeled_position}' Position",
            f"{position_fit:.1%}",
            delta=None
        )
    with col2:
        st.metric(
            f"Fit to '{player_archetype}' Archetype",
            f"{archetype_fit:.1%}",
            delta=f"+{(archetype_fit - position_fit) * 100:.1f}% better"
        )

    # Insight text
    if archetype_fit > position_fit:
        st.success(f"""
        ✅ **Key Finding:** {player} fits **{archetype_fit:.1%}** with the '{player_archetype}' archetype, 
        compared to only **{position_fit:.1%}** with the traditional '{labeled_position}' position.
        
        This **{((archetype_fit - position_fit) * 100):.1f}% improvement** demonstrates that the 15-archetype model 
        captures {player}'s unique playing style significantly better than the traditional 5-position framework.
        """)
    else:
        st.info(f"""
        ℹ️ {player} fits reasonably well with the traditional '{labeled_position}' position 
        ({position_fit:.1%} fit). However, the '{player_archetype}' archetype provides additional 
        context about their specific role within that position.
        """)
    
    # Similar players suggestion
    st.markdown("---")
    st.subheader(f"👥 Players Similar to {player}")
    
    # Find similar players within same archetype
    peers_df = df[df['archetype'] == archetype]
    player_vec = peers_df.loc[[player], Z_FEATURES]
    distances = cdist(player_vec, peers_df[Z_FEATURES], metric='euclidean')[0]
    
    results = pd.DataFrame({
        'Player': peers_df.index,
        'Similarity': 100 * (1 - distances / distances.max())
    }).sort_values('Similarity', ascending=False)
    
    similar_players = results[results['Player'] != player].head(5)
    
    cols = st.columns(5)
    for i, (_, row) in enumerate(similar_players.iterrows()):
        with cols[i]:
            st.metric(row['Player'], f"{row['Similarity']:.1f}% match")

# TOOL 2: SIMILARITY FINDER
elif app_mode == "🎯 Similarity Finder":
    st.title("🎯 Statistical Twin Finder")
    st.markdown("Find players with similar statistical profiles.")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        target = st.selectbox("Find players similar to:", sorted(df.index.tolist()))
        
        # Option to search within archetype or across all
        search_scope = st.radio(
            "Search scope:",
            ["Within same archetype", "Across all players"]
        )
    
    with col2:
        num_results = st.slider("Number of results:", 3, 10, 5)
    
    if st.button("🔍 Find Similar Players", type="primary"):
        target_data = df.loc[target]
        target_arch = target_data['archetype']
        
        if search_scope == "Within same archetype":
            search_df = df[df['archetype'] == target_arch]
        else:
            search_df = df
        
        # Calculate distances using Z-scores
        target_vec = search_df.loc[[target], Z_FEATURES]
        distances = cdist(target_vec, search_df[Z_FEATURES], metric='euclidean')[0]
        
        results = pd.DataFrame({
            'Player': search_df.index,
            'Archetype': search_df['archetype'],
            'Distance': distances
        }).sort_values('Distance')
        
        # Convert to similarity percentage
        max_dist = distances.max()
        results['Similarity'] = (100 * (1 - results['Distance'] / max_dist)).round(1)
        
        # Exclude the target player
        results = results[results['Player'] != target].head(num_results)
        
        st.markdown("---")
        st.subheader(f"📊 Players Most Similar to {target}")
        st.caption(f"Target Archetype: {target_arch}")
        
        # Display results
        for _, row in results.iterrows():
            col1, col2, col3 = st.columns([3, 2, 1])
            with col1:
                st.write(f"**{row['Player']}**")
            with col2:
                st.write(f"_{row['Archetype']}_")
            with col3:
                # Color-coded similarity
                if row['Similarity'] > 80:
                    st.success(f"{row['Similarity']}%")
                elif row['Similarity'] > 60:
                    st.info(f"{row['Similarity']}%")
                else:
                    st.warning(f"{row['Similarity']}%")
            st.divider()

# TOOL 3: ROSTER BUILDER
elif app_mode == "📊 Roster Builder":
    st.title("📊 Lineup Balance Analyzer")
    st.markdown("Select 5 players to analyze your lineup's tactical balance.")
    
    lineup = st.multiselect(
        "Select 5 players:",
        options=sorted(df.index.tolist()),
        max_selections=5,
        placeholder="Choose your starting five..."
    )
    
    if len(lineup) == 5:
        st.success("✅ Lineup Complete!")
        
        lineup_df = df.loc[lineup]
        archetypes = lineup_df['archetype'].tolist()
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("📋 Roster")
            for p in lineup:
                st.write(f"**{p}** — *{df.loc[p, 'archetype']}*")
            
            # Archetype distribution
            st.subheader("🎯 Archetype Mix")
            arch_counts = lineup_df['archetype'].value_counts()
            fig_pie = px.pie(
                values=arch_counts.values,
                names=arch_counts.index,
                hole=0.4
            )
            fig_pie.update_layout(height=300, showlegend=False)
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            st.subheader("📊 Team Profile")
            
            # Radar chart of team average vs league average
            team_avg_z = lineup_df[Z_FEATURES].mean().values.tolist()
            team_norm = [(v + 3) / 6 for v in team_avg_z]
            league_avg_norm = [0.5] * len(Z_FEATURES)  # League average is 0 Z-score = 0.5 normalized
            
            display_features = [f.replace('_Z', '').replace('_', ' ') for f in Z_FEATURES]
            
            fig_team = go.Figure()
            fig_team.add_trace(go.Scatterpolar(
                r=team_norm + [team_norm[0]],
                theta=display_features + [display_features[0]],
                fill='toself',
                name="Your Lineup",
                line_color='orange',
                line_width=2
            ))
            fig_team.add_trace(go.Scatterpolar(
                r=league_avg_norm + [league_avg_norm[0]],
                theta=display_features + [display_features[0]],
                fill='toself',
                name="League Average",
                line_color='gray',
                line_width=1,
                opacity=0.3
            ))
            fig_team.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1], showticklabels=False)),
                showlegend=True,
                height=400
            )
            st.plotly_chart(fig_team, use_container_width=True)
        
        # Scouting Report
        st.markdown("---")
        st.subheader("📝 Scouting Report")
        
        # Count player types
        big_count = sum(1 for a in archetypes if a in ARCHETYPE_GROUPS["Bigs & Interior"])
        playmaker_count = sum(1 for a in archetypes if a in ARCHETYPE_GROUPS["Playmakers"])
        scorer_count = sum(1 for a in archetypes if a in ARCHETYPE_GROUPS["Scoring Threats"])
        defender_count = sum(1 for a in archetypes if a in ARCHETYPE_GROUPS["Defensive Specialists"])
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🏀 Bigs", big_count)
        with col2:
            st.metric("🎯 Playmakers", playmaker_count)
        with col3:
            st.metric("🔥 Scorers", scorer_count)
        with col4:
            st.metric("🛡️ Defenders", defender_count)
        
        st.markdown("---")
        
        # Logic checks
        if big_count >= 3:
            st.error("⚠️ **Spacing Alert:** Too many traditional bigs. Paint will be clogged on offense, and you'll struggle defending the perimeter.")
        elif big_count == 0:
            st.warning("⚠️ **Size Alert:** No true big men. You'll get dominated on the glass and in the paint.")
        
        if playmaker_count == 0:
            st.warning("⚠️ **Playmaking Alert:** No primary ball-handler. Turnovers may be an issue.")
        
        if scorer_count >= 4:
            st.warning("⚠️ **Balance Alert:** Too many score-first players. Who's playing defense and setting screens?")
        
        if defender_count >= 3:
            st.info("💪 **Defensive Identity:** Strong defensive presence. Opposing offenses will struggle.")
        
        # Overall assessment
        unique_archetypes = len(set(archetypes))
        if big_count >= 1 and playmaker_count >= 1 and scorer_count >= 1 and 2 <= len(lineup) <= 5:
            st.success("✅ **Well-Balanced Lineup:** Good mix of size, playmaking, and scoring. This is a tactically sound rotation.")
        elif unique_archetypes >= 4:
            st.success("✅ **Versatile Lineup:** High archetype diversity gives you tactical flexibility.")
        else:
            st.info("ℹ️ **Specialized Lineup:** This is an unconventional build that could work as a specific tactical counter.")

# TOOL 4: CLUSTER ANALYSIS
elif app_mode == "📈 Cluster Analysis":
    st.title("📈 Archetype Cluster Analysis")
    st.markdown("Explore the 15 player archetypes identified by the clustering algorithm.")
    
    # Cluster selector
    cluster_options = [f"Cluster {i}: {df[df['cluster']==i]['archetype'].iloc[0]}" 
                       for i in range(15)]
    selected = st.selectbox("Select an archetype to explore:", cluster_options)
    cluster_id = int(selected.split(":")[0].replace("Cluster ", ""))
    
    cluster_df = df[df['cluster'] == cluster_id]
    archetype_name = cluster_df['archetype'].iloc[0]
    
    st.header(f"{archetype_name}")
    st.caption(f"Cluster {cluster_id} • {len(cluster_df)} Players")
    
    col1, col2 = st.columns([1, 1.5])
    
    with col1:
        st.subheader("📋 Players in this Archetype")
        
        # Sort players by how well they fit (distance to cluster center)
        cluster_center = cluster_df[Z_FEATURES].mean().values.reshape(1, -1)
        player_z = cluster_df[Z_FEATURES].values
        distances = cdist(cluster_center, player_z, metric='euclidean')[0]
        
        players_with_fit = pd.DataFrame({
            'Player': cluster_df.index,
            'Fit': 100 * (1 - distances / distances.max())
        }).sort_values('Fit', ascending=False)
        
        st.dataframe(
            players_with_fit.style.background_gradient(subset=['Fit'], cmap='Greens'),
            use_container_width=True,
            height=400
        )
    
    with col2:
        st.subheader("🎯 Archetype Profile")
        
        # Radar chart of cluster center
        _, cluster_norm = get_cluster_radar_data(cluster_id, use_z_scores=True)
        display_features = [f.replace('_Z', '').replace('_', ' ') for f in RADAR_Z_FEATURES]
        
        fig_cluster = go.Figure()
        fig_cluster.add_trace(go.Scatterpolar(
            r=cluster_norm + [cluster_norm[0]],
            theta=display_features + [display_features[0]],
            fill='toself',
            name=archetype_name,
            line_color='teal',
            line_width=2
        ))
        fig_cluster.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1], showticklabels=False)),
            showlegend=False,
            height=400
        )
        st.plotly_chart(fig_cluster, use_container_width=True)
    
    # Show top/bottom defining features
    st.markdown("---")
    st.subheader("🔍 Defining Characteristics")
    
    cluster_z_avg = cluster_df[Z_FEATURES].mean().sort_values(ascending=False)
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**↑ Well Above Average**")
        top_features = cluster_z_avg.head(5)
        for feat, val in top_features.items():
            if val > 0.5:
                st.success(f"**{feat.replace('_Z', '')}**: +{val:.2f} σ")
    with col2:
        st.write("**↓ Well Below Average**")
        bottom_features = cluster_z_avg.tail(5)
        for feat, val in bottom_features.items():
            if val < -0.5:
                st.error(f"**{feat.replace('_Z', '')}**: {val:.2f} σ")


    st.title("📊 Feature Selection Justification")
    
    st.markdown("""
    ### How Were the 14 Features Selected?
    
    The features used for clustering were selected through a three-stage process:
    
    1. **Domain Knowledge**: Initial selection based on established basketball analytics literature
    2. **Correlation Analysis**: Removal of redundant features (r > 0.90)
    3. **PCA Contribution**: Retention of features with highest variance contribution    """)
    
    # Use Z-scores from your dataframe (already scaled!)
    X_scaled = df[Z_FEATURES].values
    
    from sklearn.decomposition import PCA
    pca = PCA()
    pca.fit(X_scaled)
    
    feature_importance = np.abs(pca.components_[0])
    feature_names = RAW_FEATURES
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importance
    }).sort_values('Importance', ascending=False)
    
    # PC2 (Secondary Component) - OPTIONAL
    feature_importance_pc2 = np.abs(pca.components_[1])
    importance_df_pc2 = pd.DataFrame({
        'Feature': RAW_FEATURES,
        'Importance': feature_importance_pc2
    }).sort_values('Importance', ascending=False)
    
    fig = px.bar(
        importance_df,
        x='Importance',
        y='Feature',
        orientation='h',
        title='Feature Importance: Contribution to Primary Variance Dimension',
        color='Importance',
        color_continuous_scale='Blues'
    )
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)
    
elif app_mode == "📊 Feature Importance":
    st.title("📊 Feature Selection Justification")
    
    st.markdown("""
    ### How Were the 14 Features Selected?
    
    The features used for clustering were selected through a three-stage process:
    
    1. **Domain Knowledge**: Initial selection based on established basketball analytics literature
    2. **Correlation Analysis**: Removal of redundant features (r > 0.90)
    3. **PCA Contribution**: Retention of features with highest variance contribution
    """)
    
    # =========================================================================
    # PCA CALCULATIONS (ADD THIS BEFORE ANY FIGURES)
    # =========================================================================
    from sklearn.decomposition import PCA
    
    X_scaled = df[Z_FEATURES].values
    pca = PCA()
    pca.fit(X_scaled)
    
    # PC1 (Primary Component)
    feature_importance_pc1 = np.abs(pca.components_[0])
    importance_df_pc1 = pd.DataFrame({
        'Feature': RAW_FEATURES,
        'Importance': feature_importance_pc1
    }).sort_values('Importance', ascending=False)
    
    # PC2 (Secondary Component) - OPTIONAL
    feature_importance_pc2 = np.abs(pca.components_[1])
    importance_df_pc2 = pd.DataFrame({
        'Feature': RAW_FEATURES,
        'Importance': feature_importance_pc2
    }).sort_values('Importance', ascending=False)
    
    # Variance explained
    explained_variance = pca.explained_variance_ratio_
    
    # =========================================================================
    # NOW CREATE THE FIGURES
    # =========================================================================
    
    st.subheader("PC1: Primary Variance Dimension")
    st.caption("Captures the 'Interior Big vs. Perimeter Player' spectrum")
    
    fig1 = px.bar(
        importance_df_pc1,
        x='Importance',
        y='Feature',
        orientation='h',
        color='Importance',
        color_continuous_scale='Blues'
    )
    fig1.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig1, use_container_width=True)
    
    # Optional: Show PC2
    st.subheader("PC2: Secondary Variance Dimension")
    st.caption("Typically captures 'Playmaker vs. Scorer' or 'Efficiency vs. Volume'")
    
    fig2 = px.bar(
        importance_df_pc2,
        x='Importance',
        y='Feature',
        orientation='h',
        color='Importance',
        color_continuous_scale='Greens'
    )
    fig2.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig2, use_container_width=True)
    
    # Show cumulative variance explained
    st.subheader("Variance Explained by Principal Components")
    
    cum_var = np.cumsum(explained_variance)
    var_df = pd.DataFrame({
        'PC': [f'PC{i+1}' for i in range(len(explained_variance))],
        'Individual': explained_variance,
        'Cumulative': cum_var
    })
    
    fig3 = px.line(var_df, x='PC', y='Cumulative', markers=True,
                   title='Cumulative Variance Explained')
    fig3.add_bar(x=var_df['PC'], y=var_df['Individual'], name='Individual')
    st.plotly_chart(fig3, use_container_width=True)
    
    st.markdown(f"""
    ### Interpretation
    
    **PC1 ({explained_variance[0]:.1%} of variance):** The primary dimension separates **Interior Bigs** (high OREB, RIM_ACTIVITY, DREB) from **Perimeter Players** (high F3A_FREQ, AST_VS_USAGE).
    
    **PC2 ({explained_variance[1]:.1%} of variance):** The secondary dimension typically separates **Playmakers** from **Pure Scorers**.
    
    Together, the first two components explain **{cum_var[1]:.1%}** of total player variance.
    
    ### Conclusion
    
    No single feature dominates the variance (maximum PC1 loading = {importance_df_pc1['Importance'].max():.2f}). This confirms that player differentiation requires multiple dimensions, validating the use of 14 features for clustering.
    """)
    

#Footer
st.sidebar.markdown("---")
st.sidebar.markdown("🏀 **NBA Archetype Scout 2.0**")
st.sidebar.markdown("*Clustering based on 2024-25 NBA season data*")