# Contenido del RAG

Un archivo `.md` por documento, con cabecera YAML. Los archivos `README.md` no se ingieren.

| Campo | Valores |
|---|---|
| `titulo` | texto |
| `tipo` | `tecnica` · `psicoeducacion` · `institucional` |
| `fuente` | identificador único y estable del documento |
| `version` | texto; **súbela con cada cambio** |
| `emociones_objetivo` | lista con `alegria`, `tristeza`, `miedo`, `ira`, `asco`, `sorpresa`, `neutral` |
| `estrategia_id` | id de `config/strategies.yaml` (obligatorio en `tecnica`); `null` en el resto |
| `estado` | `PENDIENTE` (sin aprobar) · `APROBADO` |

## Reglas

- `estado: PENDIENTE` no se ingiere con `APP_ENV=prod`.
- Un documento `APROBADO` no puede contener `PENDIENTE` ni `[[` en el texto: la ingesta falla.
- Los fragmentos con `PENDIENTE` o `[[` se indexan fuera de producción, pero la búsqueda no los devuelve.
- La ingesta omite cada par (`fuente`, `version`) que ya existe. Si cambias el texto o el estado sin subir
  `version`, el cambio **no** se aplica.
- Producción debe usar su propia base de datos: lo ingerido en desarrollo no se borra al cambiar `APP_ENV`.
- Borrar un archivo no borra sus fragmentos de la base de datos.

## Ingesta

```bash
python -m chatbot.scripts.ingest            # carpeta content/; requiere RETRIEVER_BACKEND=pgvector
```
