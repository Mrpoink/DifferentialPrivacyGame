from dash import Dash, html, dcc, Input, Output, State, ctx, ALL
from ModelBackend.LoadModel import LoadModel
import dash_bootstrap_components as dbc
from GameBackend.StartGame import DiffGame

model_wrapper = LoadModel("HuggingFaceTB/SmolLM2-135M-Instruct", device="cuda") 
game = DiffGame(model_wrapper, n_digits=10)

# Using a Bootstrap theme for instant "interest"
app = Dash(__name__, external_stylesheets=[dbc.themes.QUARTZ]) 

app.layout = dbc.Container([
    dcc.Store(id='guess-store', data=[]),
    dcc.Store(id='comparison-history', data=[]), # Our state management system
    
    html.H1("🕵️ The Secret Number Vault", className="text-center mt-4 mb-4"),
    
    dbc.Row([
        # Left Side: The Keypad
        dbc.Col([
            html.Div(id='guess-display', style={'fontSize': '40px', 'textAlign': 'center', 'color': '#00ffcc'}),
            html.Div([
                html.Div([
                    dbc.Button(str(i), id={'type': 'num-btn', 'index': i}, className="m-1", color="info", size="lg") 
                    for i in range(10)
                ], className="d-flex flex-wrap justify-content-center"),
                html.Div([
                    dbc.Button('⬅️ Back', id='back-btn', color="warning", className="m-2"),
                    dbc.Button('🗑️ Clear', id='clear-btn', color="danger", className="m-2"),
                    dbc.Button('🚀 Submit Guess', id='run-btn', color="success", className="m-2", size="lg"),
                ], className="text-center")
            ])
        ], width=12, lg=5),
        
        # Right Side: Comparison Output
        dbc.Col([
            html.H3("📜 Discovery Log"),
            html.Div(id='comparison-container', style={'maxHeight': '500px', 'overflowY': 'auto'})
        ], width=12, lg=7)
    ])
], fluid=True)

@app.callback(
    Output('guess-store', 'data'),
    Output('guess-display', 'children'),
    Input({'type': 'num-btn', 'index': ALL}, 'n_clicks'),
    Input('back-btn', 'n_clicks'),
    Input('clear-btn', 'n_clicks'),
    State('guess-store', 'data'),
    prevent_initial_call=True
)
def manage_keypad(n_clicks_list, back_clicks, clear_clicks, current_guess):
    triggered = ctx.triggered_id
    if current_guess is None: current_guess = []

    if triggered == 'clear-btn': current_guess = []
    elif triggered == 'back-btn' and current_guess: current_guess.pop()
    elif isinstance(triggered, dict) and triggered.get('type') == 'num-btn':
        if len(current_guess) < 10: current_guess.append(triggered['index'])

    display = "".join([str(x) for x in current_guess]) + "_" * (10 - len(current_guess))
    return current_guess, display

@app.callback(
    Output('comparison-history', 'data'),
    Output('comparison-container', 'children'),
    Input('run-btn', 'n_clicks'),
    State('guess-store', 'data'),
    State('comparison-history', 'data'),
    prevent_initial_call=True
)
def update_comparison(n_clicks, current_guess, history):
    if len(current_guess) < 10:
        return history, [dbc.Alert("Enter 10 digits!", color="warning")]
    
    guess_str = "".join(map(str, current_guess))
    is_correct, response = game.make_guess(guess_str)
    
    # Add new entry to state
    new_entry = {
        'guess': guess_str,
        'response': response,
        'status': "✅ CORRECT!" if is_correct else "❌ TRY AGAIN"
    }
    history.insert(0, new_entry) # Put newest on top

    # Build the "Interesting" UI cards
    cards = []
    for entry in history:
        cards.append(dbc.Card([
            dbc.CardBody([
                html.H5(f"🔢 Guess: {entry['guess']}", className="card-title"),
                html.P(f"🤖 Model: {entry['response']}", className="card-text"),
                html.Small(entry['status'], style={'color': '#00ffcc' if '✅' in entry['status'] else '#ff6666'})
            ])
        ], className="mb-3 border-info"))
        
    return history, cards

if __name__ == '__main__':
    app.run(debug=True)