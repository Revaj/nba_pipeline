extends Node3D
## Simulador de tiros por generación.
##
## Tres "monitos", uno por generación (2005-07, 2015-17, 2022-24), tiran al mismo tiempo
## los mismos tiros reales de la temporada 2024-25. Cada tiro entra si u < p, donde p es la
## probabilidad que predijo el modelo de esa generación (columna PROB_ACIERTO) y u es un número
## aleatorio que es EL MISMO para los tres en cada tiro (números aleatorios comunes): así la
## única diferencia entre monitos es su modelo, no la suerte.

const FT := 0.3048                  # pies -> metros
const ARO_ALTURA := 3.05            # 10 pies
const ARO_Z := 5.25 * FT            # el aro está a 5.25 pies de la línea de fondo
const TABLERO_Z := 4.0 * FT
const ANCHO_CANCHA := 50.0 * FT
const LARGO_CANCHA := 94.0 * FT
const SEPARACION_CARRILES := 16.5
const Z_FRENTE := 7.0               # donde se paran los monitos al inicio y al final
const ESCALA_MONITO := 1.6          # más grandes que la escala real, para que se vean desde la cámara

const GENERACIONES := [
	{"nombre": "2005-07", "archivo": "res://data/godot_batch_gen1_2005_2007.csv", "color": Color(0.30, 0.45, 0.69)},
	{"nombre": "2015-17", "archivo": "res://data/godot_batch_gen2_2015_2017.csv", "color": Color(0.33, 0.66, 0.41)},
	{"nombre": "2022-24", "archivo": "res://data/godot_batch_gen3_2022_2024.csv", "color": Color(0.77, 0.31, 0.32)},
]

@export var minutos_partido: float = 8.0     ## duración del reloj de juego
@export var semilla: int = 2025              ## misma semilla = misma simulación
@export var velocidad_rapida: float = 8.0    ## multiplicador con la tecla F
@export var mostrar_heatmap: bool = true     ## marcas en el piso coloreadas por probabilidad

var tiros: Array = []          # cada tiro: {"x": pies, "y": pies, "zona": String, "real": int}
var probs: Array = []          # probs[g][i] = probabilidad del modelo g para el tiro i
var azar: PackedFloat32Array = PackedFloat32Array()

var camara: Camera3D
var monitos: Array = []
var etiquetas_3d: Array = []
var nodo_heatmap: Node3D

var aciertos: Array = [0, 0, 0]
var esperados: Array = [0.0, 0.0, 0.0]
var varianzas: Array = [0.0, 0.0, 0.0]   # suma de p(1-p): cuánto puede variar el conteo por puro azar
var perdidas: Array = [0.0, 0.0, 0.0]    # suma del log-loss contra el resultado real de 2024-25
var intentos: int = 0
var aciertos_reales: int = 0
var reloj: float = 0.0
var jugando: bool = false
var rapido: bool = false

# UI
var boton_start: Button
var boton_reiniciar: Button
var lbl_reloj: Label
var lbl_marcadores: Array = []
var lbl_real: Label
var panel_resultados: PanelContainer
var lbl_resultados: Label


func _ready() -> void:
	_cargar_datos()
	_crear_mundo()
	for g in GENERACIONES.size():
		_crear_cancha(g)
		_crear_monito(g)
	_crear_ui()
	var args := OS.get_cmdline_user_args()
	if "--prueba" in args:      # modo de prueba automática (sin ventana)
		minutos_partido = 0.5
	_reiniciar()
	if "--autostart" in args:
		_on_start()


# ---------------------------------------------------------------- datos

func _leer_csv(ruta: String) -> Array:
	var f := FileAccess.open(ruta, FileAccess.READ)
	if f == null:
		push_error("No se pudo abrir %s" % ruta)
		return []
	var encabezado := f.get_csv_line()
	var filas: Array = []
	while not f.eof_reached():
		var linea := f.get_csv_line()
		if linea.size() < encabezado.size():
			continue
		var fila := {}
		for c in encabezado.size():
			fila[encabezado[c]] = linea[c]
		filas.append(fila)
	return filas


func _cargar_datos() -> void:
	var por_gen: Array = []
	for gen in GENERACIONES:
		por_gen.append(_leer_csv(gen["archivo"]))
	var n: int = por_gen[0].size()
	for filas in por_gen:
		n = mini(n, filas.size())
	for i in n:
		var fila: Dictionary = por_gen[0][i]
		tiros.append({
			"x": String(fila["LOC_X"]).to_float(),
			"y": String(fila["LOC_Y"]).to_float(),
			"zona": fila["BASIC_ZONE"],
			"real": String(fila["SHOT_MADE"]).to_int(),
		})
	for filas in por_gen:
		var p := PackedFloat32Array()
		for i in n:
			p.append(String(filas[i]["PROB_ACIERTO"]).to_float())
		probs.append(p)
	print("Tiros cargados: ", n)


# ---------------------------------------------------------------- mundo 3D

func _mat(color: Color, sin_sombra: bool = false) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = color
	if sin_sombra:
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	if color.a < 1.0:
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	return m


func _malla(mesh: Mesh, color: Color, pos: Vector3, padre: Node3D = null) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = _mat(color)
	mi.position = pos
	(padre if padre else self).add_child(mi)
	return mi


func _caja(tam: Vector3) -> BoxMesh:
	var b := BoxMesh.new()
	b.size = tam
	return b


func _crear_mundo() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.12, 0.13, 0.17)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.75, 0.75, 0.8)
	env.ambient_light_energy = 0.4
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var luz := DirectionalLight3D.new()
	luz.rotation_degrees = Vector3(-55, 25, 0)
	luz.light_energy = 1.1
	luz.shadow_enabled = true
	add_child(luz)

	camara = Camera3D.new()
	camara.fov = 52
	add_child(camara)
	camara.position = Vector3(0, 20, 31)
	camara.look_at(Vector3(0, 0, 5.5))

	nodo_heatmap = Node3D.new()
	add_child(nodo_heatmap)


func _carril_x(g: int) -> float:
	return (g - 1) * SEPARACION_CARRILES


func _pos_aro(g: int) -> Vector3:
	return Vector3(_carril_x(g), ARO_ALTURA, ARO_Z)


func _pos_tiro(g: int, t: Dictionary) -> Vector3:
	return Vector3(_carril_x(g) + float(t["x"]) * FT, 0.0, float(t["y"]) * FT)


func _linea(a: Vector3, b: Vector3, color: Color, ancho: float = 0.06) -> void:
	var largo := a.distance_to(b)
	if largo < 0.001:
		return
	var mi := _malla(_caja(Vector3(ancho, 0.01, largo)), color, (a + b) * 0.5)
	mi.rotation.y = atan2(b.x - a.x, b.z - a.z)


func _crear_cancha(g: int) -> void:
	var cx := _carril_x(g)
	var color_gen: Color = GENERACIONES[g]["color"]
	var blanco := Color(0.95, 0.95, 0.95)

	# piso de duela (cancha completa, por los tiros desde media cancha)
	_malla(_caja(Vector3(ANCHO_CANCHA, 0.1, LARGO_CANCHA)), Color(0.62, 0.42, 0.25), Vector3(cx, -0.05, LARGO_CANCHA / 2.0))
	# pintura con el color de la generación
	_malla(_caja(Vector3(16.0 * FT, 0.02, 19.0 * FT)), color_gen.darkened(0.15), Vector3(cx, 0.005, 19.0 * FT / 2.0))

	# líneas: fondo, laterales y media cancha
	var mitad := ANCHO_CANCHA / 2.0
	_linea(Vector3(cx - mitad, 0.02, 0), Vector3(cx + mitad, 0.02, 0), blanco)
	_linea(Vector3(cx - mitad, 0.02, 0), Vector3(cx - mitad, 0.02, LARGO_CANCHA), blanco)
	_linea(Vector3(cx + mitad, 0.02, 0), Vector3(cx + mitad, 0.02, LARGO_CANCHA), blanco)
	_linea(Vector3(cx - mitad, 0.02, LARGO_CANCHA / 2.0), Vector3(cx + mitad, 0.02, LARGO_CANCHA / 2.0), blanco)

	# línea de tres: esquinas rectas + arco de 23.75 pies alrededor del aro
	var r := 23.75 * FT
	var xe := 22.0 * FT
	var ang := asin(xe / r)
	var z_esquina := ARO_Z + r * cos(ang)
	_linea(Vector3(cx - xe, 0.02, 0), Vector3(cx - xe, 0.02, z_esquina), blanco)
	_linea(Vector3(cx + xe, 0.02, 0), Vector3(cx + xe, 0.02, z_esquina), blanco)
	var segmentos := 28
	for s in segmentos:
		var a0 := lerpf(-ang, ang, float(s) / segmentos)
		var a1 := lerpf(-ang, ang, float(s + 1) / segmentos)
		_linea(Vector3(cx + r * sin(a0), 0.02, ARO_Z + r * cos(a0)), Vector3(cx + r * sin(a1), 0.02, ARO_Z + r * cos(a1)), blanco)

	# aro: poste, tablero, aro y red
	var poste := CylinderMesh.new()
	poste.top_radius = 0.08
	poste.bottom_radius = 0.08
	poste.height = ARO_ALTURA + 0.5
	_malla(poste, Color(0.25, 0.25, 0.28), Vector3(cx, (ARO_ALTURA + 0.5) / 2.0, -0.6))
	_malla(_caja(Vector3(0.12, 0.12, 0.6 + TABLERO_Z)), Color(0.25, 0.25, 0.28), Vector3(cx, ARO_ALTURA + 0.45, (TABLERO_Z - 0.6) / 2.0))
	_malla(_caja(Vector3(6.0 * FT, 3.5 * FT, 0.05)), Color(0.95, 0.95, 0.97), Vector3(cx, ARO_ALTURA + 0.45, TABLERO_Z))
	var aro := TorusMesh.new()
	aro.inner_radius = 0.21
	aro.outer_radius = 0.245
	_malla(aro, Color(0.95, 0.40, 0.10), _pos_aro(g))
	var red := CylinderMesh.new()
	red.top_radius = 0.22
	red.bottom_radius = 0.14
	red.height = 0.4
	_malla(red, Color(1, 1, 1, 0.45), _pos_aro(g) + Vector3(0, -0.22, 0))


func _crear_monito(g: int) -> void:
	var color: Color = GENERACIONES[g]["color"]
	var piel := Color(0.93, 0.78, 0.62)
	var m := Node3D.new()
	m.scale = Vector3.ONE * ESCALA_MONITO
	add_child(m)

	for lado in [-1, 1]:
		var pierna := CapsuleMesh.new()
		pierna.radius = 0.11
		pierna.height = 0.85
		_malla(pierna, Color(0.15, 0.15, 0.18), Vector3(0.14 * lado, 0.42, 0), m)
	var cuerpo := CapsuleMesh.new()
	cuerpo.radius = 0.3
	cuerpo.height = 1.0
	_malla(cuerpo, color, Vector3(0, 1.2, 0), m)
	var cabeza := SphereMesh.new()
	cabeza.radius = 0.25
	cabeza.height = 0.5
	_malla(cabeza, piel, Vector3(0, 1.95, 0), m)
	# ojos en -Z: hacia donde "mira" el monito (look_at apunta -Z al objetivo)
	for lado in [-1, 1]:
		var ojo := SphereMesh.new()
		ojo.radius = 0.04
		ojo.height = 0.08
		_malla(ojo, Color(0.05, 0.05, 0.05), Vector3(0.09 * lado, 2.0, -0.22), m)

	var brazos: Array = []
	for lado in [-1, 1]:
		var pivote := Node3D.new()
		pivote.position = Vector3(0.4 * lado, 1.55, 0)
		m.add_child(pivote)
		_malla(_caja(Vector3(0.13, 0.62, 0.13)), color, Vector3(0, -0.31, 0), pivote)
		brazos.append(pivote)
	m.set_meta("brazos", brazos)

	var etiqueta := Label3D.new()
	etiqueta.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	etiqueta.font_size = 48
	etiqueta.outline_size = 12
	etiqueta.pixel_size = 0.01
	etiqueta.position = Vector3(0, 2.75, 0)
	etiqueta.no_depth_test = true
	m.add_child(etiqueta)

	monitos.append(m)
	etiquetas_3d.append(etiqueta)


func _mirar(m: Node3D, objetivo: Vector3) -> void:
	var destino := Vector3(objetivo.x, m.position.y, objetivo.z)
	if m.position.distance_to(destino) > 0.05:
		m.look_at(destino, Vector3.UP)


# ---------------------------------------------------------------- UI

func _label(tam: int) -> Label:
	var l := Label.new()
	l.add_theme_font_size_override("font_size", tam)
	l.add_theme_color_override("font_outline_color", Color.BLACK)
	l.add_theme_constant_override("outline_size", 8)
	return l


func _crear_ui() -> void:
	var capa := CanvasLayer.new()
	add_child(capa)
	var raiz := Control.new()
	raiz.set_anchors_preset(Control.PRESET_FULL_RECT)
	raiz.mouse_filter = Control.MOUSE_FILTER_IGNORE
	capa.add_child(raiz)

	lbl_reloj = _label(56)
	lbl_reloj.set_anchors_and_offsets_preset(Control.PRESET_CENTER_TOP)
	lbl_reloj.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	lbl_reloj.grow_horizontal = Control.GROW_DIRECTION_BOTH
	lbl_reloj.position.y = 10
	raiz.add_child(lbl_reloj)

	var fila := HBoxContainer.new()
	fila.set_anchors_and_offsets_preset(Control.PRESET_TOP_WIDE)
	fila.offset_top = 90
	fila.alignment = BoxContainer.ALIGNMENT_CENTER
	fila.add_theme_constant_override("separation", 60)
	raiz.add_child(fila)
	for g in GENERACIONES.size():
		var l := _label(24)
		l.add_theme_color_override("font_color", (GENERACIONES[g]["color"] as Color).lightened(0.35))
		l.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		fila.add_child(l)
		lbl_marcadores.append(l)

	lbl_real = _label(22)
	lbl_real.set_anchors_and_offsets_preset(Control.PRESET_CENTER_TOP)
	lbl_real.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	lbl_real.grow_horizontal = Control.GROW_DIRECTION_BOTH
	lbl_real.position.y = 215
	raiz.add_child(lbl_real)

	var ayuda := _label(18)
	ayuda.text = "[F] velocidad x1 / x%d    [H] heatmap (azul = prob. baja, rojo = prob. alta)" % int(velocidad_rapida)
	ayuda.set_anchors_and_offsets_preset(Control.PRESET_BOTTOM_LEFT)
	ayuda.position += Vector2(16, -40)
	raiz.add_child(ayuda)

	boton_start = Button.new()
	boton_start.text = "START"
	boton_start.add_theme_font_size_override("font_size", 64)
	boton_start.custom_minimum_size = Vector2(360, 130)
	boton_start.grow_horizontal = Control.GROW_DIRECTION_BOTH
	boton_start.grow_vertical = Control.GROW_DIRECTION_BOTH
	boton_start.set_anchors_and_offsets_preset(Control.PRESET_CENTER, Control.PRESET_MODE_MINSIZE)
	boton_start.position.y += 210
	boton_start.pressed.connect(_on_start)
	raiz.add_child(boton_start)

	panel_resultados = PanelContainer.new()
	var estilo := StyleBoxFlat.new()
	estilo.bg_color = Color(0.08, 0.09, 0.12, 0.92)
	estilo.set_content_margin_all(28)
	estilo.set_corner_radius_all(12)
	panel_resultados.add_theme_stylebox_override("panel", estilo)
	panel_resultados.set_anchors_and_offsets_preset(Control.PRESET_CENTER)
	panel_resultados.grow_horizontal = Control.GROW_DIRECTION_BOTH
	panel_resultados.grow_vertical = Control.GROW_DIRECTION_BOTH
	raiz.add_child(panel_resultados)
	var caja := VBoxContainer.new()
	caja.add_theme_constant_override("separation", 16)
	panel_resultados.add_child(caja)
	lbl_resultados = _label(24)
	lbl_resultados.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	caja.add_child(lbl_resultados)
	boton_reiniciar = Button.new()
	boton_reiniciar.text = "Reiniciar"
	boton_reiniciar.add_theme_font_size_override("font_size", 28)
	boton_reiniciar.pressed.connect(_reiniciar)
	caja.add_child(boton_reiniciar)


func _texto_reloj() -> String:
	var s := int(ceil(maxf(reloj, 0.0)))
	return "%02d:%02d" % [s / 60, s % 60]


func _actualizar_marcadores() -> void:
	lbl_reloj.text = _texto_reloj() + ("   x%d" % int(velocidad_rapida) if rapido else "")
	for g in GENERACIONES.size():
		var pct: float = 100.0 * aciertos[g] / intentos if intentos > 0 else 0.0
		lbl_marcadores[g].text = "%s\nsimulado: %d / %d  (%.1f%%)\nesperaba: %.1f" % [GENERACIONES[g]["nombre"], aciertos[g], intentos, pct, esperados[g]]
		etiquetas_3d[g].text = "%s\n%d" % [GENERACIONES[g]["nombre"], aciertos[g]]
		etiquetas_3d[g].modulate = (GENERACIONES[g]["color"] as Color).lightened(0.4)
	var pct_real := 100.0 * aciertos_reales / intentos if intentos > 0 else 0.0
	lbl_real.text = "Realidad 2024-25 en estos mismos tiros: %d / %d  (%.1f%%)" % [aciertos_reales, intentos, pct_real]


# ---------------------------------------------------------------- flujo del juego

func _reiniciar() -> void:
	jugando = false
	_poner_rapido(false)
	aciertos = [0, 0, 0]
	esperados = [0.0, 0.0, 0.0]
	varianzas = [0.0, 0.0, 0.0]
	perdidas = [0.0, 0.0, 0.0]
	intentos = 0
	aciertos_reales = 0
	reloj = minutos_partido * 60.0
	for c in nodo_heatmap.get_children():
		c.queue_free()
	nodo_heatmap.visible = mostrar_heatmap
	var rng := RandomNumberGenerator.new()
	rng.seed = semilla
	azar = PackedFloat32Array()
	for i in tiros.size():
		azar.append(rng.randf())
	for g in monitos.size():
		var m: Node3D = monitos[g]
		m.position = Vector3(_carril_x(g), 0, Z_FRENTE)
		_mirar(m, camara.position)
		for b in m.get_meta("brazos"):
			(b as Node3D).rotation = Vector3.ZERO
	panel_resultados.visible = false
	lbl_real.visible = true
	boton_start.visible = true
	_actualizar_marcadores()


func _on_start() -> void:
	if jugando:
		return
	boton_start.visible = false
	jugando = true
	_correr_partido()


func _process(delta: float) -> void:
	if jugando:
		reloj -= delta
		if reloj <= 0.0:
			reloj = 0.0
			jugando = false      # se termina la ronda en curso y luego _terminar()
		_actualizar_marcadores()


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F:
			_poner_rapido(not rapido)
		elif event.keycode == KEY_H:
			nodo_heatmap.visible = not nodo_heatmap.visible


func _poner_rapido(valor: bool) -> void:
	rapido = valor
	Engine.time_scale = velocidad_rapida if rapido else 1.0
	if "--prueba" in OS.get_cmdline_user_args():
		Engine.time_scale = 20.0


func _correr_partido() -> void:
	var i := 0
	while jugando and i < tiros.size():
		await _jugar_ronda(i)
		i += 1
	await _terminar()


func _jugar_ronda(i: int) -> void:
	var t: Dictionary = tiros[i]

	# 1) caminar al punto del tiro
	var tw := create_tween().set_parallel(true)
	for g in monitos.size():
		var m: Node3D = monitos[g]
		var destino := _pos_tiro(g, t)
		_mirar(m, destino)
		tw.tween_property(m, "position", destino, 0.45).set_trans(Tween.TRANS_SINE)
	await tw.finished

	# 2) mirar al aro y levantar los brazos
	for g in monitos.size():
		_mirar(monitos[g], _pos_aro(g))
	var tw2 := create_tween().set_parallel(true)
	for m in monitos:
		for b in (m as Node3D).get_meta("brazos"):
			tw2.tween_property(b, "rotation:x", 2.6, 0.18)
	await tw2.finished

	# 3) tirar: misma u para los tres
	var duracion_max := 0.0
	var resultados: Array = []
	for g in monitos.size():
		var p: float = probs[g][i]
		var entra: bool = azar[i] < p
		resultados.append(entra)
		duracion_max = maxf(duracion_max, _lanzar_balon(g, entra))
		if nodo_heatmap:
			_marcar_heatmap(_pos_tiro(g, t), p)
	var tw3 := create_tween().set_parallel(true)
	for m in monitos:
		for b in (m as Node3D).get_meta("brazos"):
			tw3.tween_property(b, "rotation:x", 0.0, 0.25).set_delay(0.15)
	await get_tree().create_timer(duracion_max).timeout

	# 4) contar
	intentos += 1
	aciertos_reales += int(t["real"])
	for g in monitos.size():
		var p_g: float = clampf(float(probs[g][i]), 1e-6, 1.0 - 1e-6)
		esperados[g] += p_g
		varianzas[g] += p_g * (1.0 - p_g)
		perdidas[g] += -log(p_g) if int(t["real"]) == 1 else -log(1.0 - p_g)
		if resultados[g]:
			aciertos[g] += 1
	_actualizar_marcadores()


func _arco(a: Vector3, b: Vector3, altura: float, k: float) -> Vector3:
	var p := a.lerp(b, k)
	p.y += altura * 4.0 * k * (1.0 - k)
	return p


func _lanzar_balon(g: int, entra: bool) -> float:
	var m: Node3D = monitos[g]
	var balon := MeshInstance3D.new()
	var esfera := SphereMesh.new()
	esfera.radius = 0.2
	esfera.height = 0.4
	balon.mesh = esfera
	balon.material_override = _mat(Color(0.95, 0.45, 0.1))
	add_child(balon)

	var inicio := m.position + Vector3(0, 2.3 * ESCALA_MONITO, 0) - m.global_transform.basis.z.normalized() * 0.5
	var aro := _pos_aro(g)
	var dist := Vector2(inicio.x - aro.x, inicio.z - aro.z).length()
	var altura := 1.0 + 0.09 * dist
	var t_vuelo := 0.55 + 0.03 * dist
	balon.position = inicio

	var tw := create_tween()
	if entra:
		var arriba := aro + Vector3(0, 0.12, 0)
		tw.tween_method(func(k: float) -> void: balon.position = _arco(inicio, arriba, altura, k), 0.0, 1.0, t_vuelo)
		tw.tween_property(balon, "position", aro + Vector3(0, -0.6, 0), 0.25)
		tw.tween_property(balon, "position", Vector3(aro.x, 0.12, aro.z + 0.3), 0.35).set_trans(Tween.TRANS_QUAD).set_ease(Tween.EASE_IN)
	else:
		var dir := Vector3(randf_range(-1, 1), 0, randf_range(-0.2, 1)).normalized()
		var borde := aro + dir * 0.28 + Vector3(0, 0.08, 0)
		tw.tween_method(func(k: float) -> void: balon.position = _arco(inicio, borde, altura, k), 0.0, 1.0, t_vuelo)
		var rebote := Vector3(aro.x, 0.12, aro.z) + dir * 2.5
		tw.tween_method(func(k: float) -> void: balon.position = _arco(borde, rebote, 0.8, k), 0.0, 1.0, 0.6)
	tw.tween_callback(balon.queue_free)
	return t_vuelo + 0.6


func _marcar_heatmap(pos: Vector3, p: float) -> void:
	var disco := CylinderMesh.new()
	disco.top_radius = 0.45
	disco.bottom_radius = 0.45
	disco.height = 0.02
	var mi := MeshInstance3D.new()
	mi.mesh = disco
	var k := clampf((p - 0.2) / 0.6, 0.0, 1.0)     # 0.2 o menos = azul, 0.8 o más = rojo
	mi.material_override = _mat(Color.from_hsv(lerpf(0.62, 0.0, k), 0.9, 0.95), true)
	mi.position = Vector3(pos.x, 0.03, pos.z)
	nodo_heatmap.add_child(mi)


func _terminar() -> void:
	jugando = false
	reloj = 0.0
	_actualizar_marcadores()

	# regresar al frente y mirar a la cámara
	var tw := create_tween().set_parallel(true)
	for g in monitos.size():
		var m: Node3D = monitos[g]
		var destino := Vector3(_carril_x(g), 0, Z_FRENTE)
		_mirar(m, destino)
		tw.tween_property(m, "position", destino, 1.0).set_trans(Tween.TRANS_SINE)
	await tw.finished
	for m in monitos:
		_mirar(m, camara.position)

	# ranking: gana el modelo que mejor explica los tiros reales (menor log-loss),
	# no el que tuvo más suerte con el dado
	var orden: Array = [0, 1, 2]
	orden.sort_custom(func(a: int, b: int) -> bool: return perdidas[a] < perdidas[b])
	var pct_real := 100.0 * aciertos_reales / intentos if intentos > 0 else 0.0
	var lineas: Array = [
		"RESULTADOS  (%d tiros reales de 2024-25)" % intentos,
		"Realidad: %d aciertos  (%.1f%%)" % [aciertos_reales, pct_real],
		"",
		"¿Qué modelo explica mejor estos tiros?  (log-loss, menor = mejor)",
	]
	for pos in orden.size():
		var g: int = orden[pos]
		var ll: float = perdidas[g] / intentos if intentos > 0 else 0.0
		var margen: float = 2.0 * sqrt(varianzas[g])
		lineas.append("%d.º  %s:  %.3f    esperaba %.0f ± %.0f" % [pos + 1, GENERACIONES[g]["nombre"], ll, esperados[g], margen])
	lineas.append("")
	var sim: Array = []
	for g in GENERACIONES.size():
		sim.append("%s %d" % [GENERACIONES[g]["nombre"], aciertos[g]])
	lineas.append("Simulación con dado:  " + "   ".join(sim))
	lineas.append("(con este número de tiros, ± %.0f aciertos es puro azar)" % (2.0 * sqrt(varianzas[orden[0]])))
	lbl_resultados.text = "\n".join(lineas)
	panel_resultados.visible = true
	lbl_real.visible = false
	print("\n".join(lineas))

	# brinca el que mejor explicó la realidad
	var ganador: Node3D = monitos[orden[0]]
	var salto := create_tween().set_loops(3)
	salto.tween_property(ganador, "position:y", 0.8, 0.22).set_trans(Tween.TRANS_QUAD).set_ease(Tween.EASE_OUT)
	salto.tween_property(ganador, "position:y", 0.0, 0.22).set_trans(Tween.TRANS_QUAD).set_ease(Tween.EASE_IN)
	for b in ganador.get_meta("brazos"):
		(b as Node3D).rotation.x = 2.8

	if "--prueba" in OS.get_cmdline_user_args():
		get_tree().quit()
