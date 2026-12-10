# Cambios de poi-vision-inspector

Qué cambia en cada versión y por qué, para quien usa el inspector. Formato: [semver](https://semver.org/lang/es/).

## 1.1.0 — 10/12/2026

### Nuevo
- La frase con la que el modelo explica cada lectura (`evidence`) sale en castellano por defecto. Se puede cambiar con el campo opcional `language` de la configuración (`es`, `en`, `eu`, `ca`, `gl`, `fr`, `de`, `it`, `pt` o un nombre de idioma). Solo admite letras, espacios y guiones, para que no se pueda colar texto en la pregunta al modelo. Las configuraciones sin `language` siguen valiendo y el contrato JSON de las lecturas no cambia. La huella del prompt cambia, como debe.
(#2, PR #4)

### Por dentro
- El código se organiza por dominio (`configuracion/`, `pregunta/`, `proveedores/`, `inspeccion/`, `simulacion/`, `evaluacion/`, `servicio/`), con una prueba de arquitectura. El comando `poi-inspect` no cambia, pero los módulos internos de antes (`poi_inspector.config`, `.providers`, `.service`…) ya no existen. (#3, PR #5)
