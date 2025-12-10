import json

try:
    with open('data/raw/transmilenio_network.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print('✅ JSON válido')
    print(f'Nodos: {len(data["nodes"])} estaciones')
    print(f'Aristas: {len(data["edges"])} conexiones')
    print('Primera estación:', data['nodes'][0])
    print('Última estación:', data['nodes'][-1])
    
except Exception as e:
    print(f'❌ Error: {e}')