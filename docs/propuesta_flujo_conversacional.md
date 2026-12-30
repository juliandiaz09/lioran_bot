# Propuesta: flujo conversacional (Fase D)

**Estado: PENDIENTE de tu aprobación. No hay código de esto.** Los textos al estudiante y el consentimiento
necesitan aprobación de psicología / Bienestar y del comité de ética.

## Regla que manda sobre todo lo demás

**Todo texto libre del estudiante pasa primero por el detector de riesgo del backend.** n8n no interpreta
texto ni responde por su cuenta a lo que alguien escribe: "chao, ya no aguanto más" parece una despedida y es
un mensaje de riesgo.

## Reparto

| Tema | n8n | Backend |
|---|---|---|
| Canal, botones, orden de pantallas | Sí | No |
| Detectar riesgo y responder en crisis | No | Sí |
| Reconocer saludo, despedida y "sí me sirvió" en texto libre | No | Sí |
| Texto del consentimiento y botones | Muestra | Guarda y exige |
| Retroalimentación con botones | Llama `POST /v1/feedback` | Registra |
| Aviso de crisis a una persona | Recibe el webhook y notifica | Envía el webhook |

## Saludo y despedida

- El backend los reconoce solo si el mensaje **completo** coincide con una lista cerrada ("hola", "buenas
  noches", "chao", "gracias, adiós"), el riesgo por reglas es `NONE` y no hay riesgo reciente en la
  conversación.
- Responde con una plantilla fija, sin clasificar, sin estrategia y sin LLM.
- Ante cualquier duda, el mensaje sigue el flujo normal.
- La respuesta de `/v1/analyze` añade el campo `intencion`: `saludo`, `despedida`, `valoracion_positiva`,
  `valoracion_negativa` o `mensaje`.

## Consentimiento

1. En el primer contacto n8n muestra el texto aprobado, con botones **Acepto** y **No acepto**.
2. n8n envía la decisión a un endpoint nuevo, `POST /v1/consent` (`user_ref`, versión del texto, decisión).
3. El backend la guarda en una tabla nueva y la exige antes de almacenar mensajes.
4. Si el texto cambia de versión, se pide de nuevo.
5. **Sin consentimiento**, un mensaje de riesgo alto recibe igual la respuesta de crisis, sin guardar el texto.
   Los demás reciben la invitación a aceptar.

## Retroalimentación

- n8n muestra los botones 👍 / 👎 **solo si `estrategia` no es `null`**, guardando el `trace_id`.
- El botón llama a `POST /v1/feedback`. No pasa por `/v1/analyze`.
- Si el estudiante escribe "sí me sirvió", lo envía a `/v1/analyze` como cualquier mensaje. Si la respuesta trae
  `intencion = valoracion_positiva`, n8n llama a `/v1/feedback` con el último `trace_id` que tenía botones.
- "Sí me sirvió, pero igual me siento muy mal" no coincide con la lista cerrada: sigue el flujo normal.
- Un 409 (ya calificado o sin estrategia) no se muestra como error al estudiante.

## Si el backend no responde

n8n debe contestar con un mensaje fijo aprobado que incluya el 123. Es el único texto que n8n emite por
iniciativa propia.

## Preguntas para decidir

1. ¿El consentimiento se guarda en el backend (propuesto) o solo en n8n?
2. ¿Qué pasa con menores de edad? Puede haber estudiantes menores de 18.
3. Sin consentimiento, ¿se puede registrar el evento de crisis y avisar a Bienestar? Lo decide ética.
4. ¿Cuánto dura una conversación antes de saludar o pedir consentimiento otra vez?
5. ¿El webhook de n8n exigirá una cabecera de autenticación? Hoy el backend no envía ninguna; la protección es
   una URL difícil de adivinar.
