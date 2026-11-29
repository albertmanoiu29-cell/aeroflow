"""Interface languages: Romanian, German, Spanish and French for the menus and the main commands.

The program's texts are English literals; this module translates the menu bar (menu titles and their commands)
at start-up by exact lookup, keeping the mnemonic (&) and the ellipsis (…). Untranslated texts stay in English,
so a missing entry never breaks anything. The language is chosen in Appearance and applies at the next start.
"""

from __future__ import annotations

from typing import Optional

LANGUAGES: dict[str, str] = {"en": "English", "ro": "Română", "de": "Deutsch", "es": "Español", "fr": "Français"}

# English text (without & and …) -> (ro, de, es, fr)
_T: dict[str, tuple[str, str, str, str]] = {
    "File": ("Fișier", "Datei", "Archivo", "Fichier"),
    "Edit": ("Editare", "Bearbeiten", "Editar", "Édition"),
    "View": ("Vizualizare", "Ansicht", "Ver", "Affichage"),
    "Simulation": ("Simulare", "Simulation", "Simulación", "Simulation"),
    "Tools": ("Instrumente", "Werkzeuge", "Herramientas", "Outils"),
    "Help": ("Ajutor", "Hilfe", "Ayuda", "Aide"),
    "More analyses": ("Mai multe analize", "Weitere Analysen", "Más análisis", "Autres analyses"),
    "Open project": ("Deschide proiect", "Projekt öffnen", "Abrir proyecto", "Ouvrir un projet"),
    "Open recent": ("Deschise recent", "Zuletzt geöffnet", "Abiertos recientemente", "Récents"),
    "Save project": ("Salvează proiectul", "Projekt speichern", "Guardar proyecto", "Enregistrer le projet"),
    "Save project as": ("Salvează proiectul ca", "Projekt speichern unter", "Guardar proyecto como",
                        "Enregistrer le projet sous"),
    "New from template": ("Nou din șablon", "Neu aus Vorlage", "Nuevo desde plantilla", "Nouveau depuis un modèle"),
    "Import geometry": ("Importă geometrie", "Geometrie importieren", "Importar geometría", "Importer une géométrie"),
    "Import experimental data": ("Importă date experimentale", "Messdaten importieren", "Importar datos experimentales",
                                 "Importer des données expérimentales"),
    "Export report": ("Exportă raportul", "Bericht exportieren", "Exportar informe", "Exporter le rapport"),
    "Combined report (PDF)": ("Raport combinat (PDF)", "Gesamtbericht (PDF)", "Informe combinado (PDF)",
                              "Rapport combiné (PDF)"),
    "Export polar CSV": ("Exportă polara CSV", "Polare als CSV exportieren", "Exportar polar CSV", "Exporter la polaire CSV"),
    "Save screenshot": ("Salvează captura de ecran", "Bildschirmfoto speichern", "Guardar captura", "Enregistrer une capture"),
    "Open data folder": ("Deschide dosarul de date", "Datenordner öffnen", "Abrir carpeta de datos", "Ouvrir le dossier de données"),
    "Quit": ("Ieșire", "Beenden", "Salir", "Quitter"),
    "Undo geometry change": ("Anulează modificarea geometriei", "Geometrieänderung rückgängig", "Deshacer cambio de geometría",
                             "Annuler la modification de géométrie"),
    "Repair mesh": ("Repară rețeaua", "Netz reparieren", "Reparar malla", "Réparer le maillage"),
    "Centre model": ("Centrează modelul", "Modell zentrieren", "Centrar modelo", "Centrer le modèle"),
    "Home": ("Acasă", "Start", "Inicio", "Accueil"),
    "Wind tunnel": ("Tunel aerodinamic", "Windkanal", "Túnel de viento", "Soufflerie"),
    "Polar analysis": ("Analiza polarei", "Polarenanalyse", "Análisis de polar", "Analyse de polaire"),
    "Live Flow Lab": ("Laborator de curgere live", "Live-Strömungslabor", "Laboratorio de flujo en vivo",
                      "Laboratoire d'écoulement en direct"),
    "Supersonic Lab": ("Laborator supersonic", "Überschall-Labor", "Laboratorio supersónico", "Laboratoire supersonique"),
    "Rocket Nozzle Lab": ("Laborator de ajutaje", "Raketendüsen-Labor", "Laboratorio de toberas", "Laboratoire de tuyères"),
    "Command palette": ("Paleta de comenzi", "Befehlspalette", "Paleta de comandos", "Palette de commandes"),
    "Preferences (theme, accent, interface size)": ("Preferințe (temă, accent, mărime)", "Einstellungen (Design, Akzent, Größe)",
                                                    "Preferencias (tema, acento, tamaño)", "Préférences (thème, accent, taille)"),
    "Units": ("Unități", "Einheiten", "Unidades", "Unités"),
    "Layouts": ("Aranjamente", "Layouts", "Diseños", "Dispositions"),
    "Reset panel layout": ("Resetează panourile", "Bedienfelder zurücksetzen", "Restablecer paneles", "Réinitialiser les panneaux"),
    "Run": ("Rulează", "Starten", "Ejecutar", "Lancer"),
    "Abort": ("Oprește", "Abbrechen", "Detener", "Arrêter"),
    "Parametric study": ("Studiu parametric", "Parameterstudie", "Estudio paramétrico", "Étude paramétrique"),
    "Design of experiments (batch runs)": ("Plan de experimente (rulări în serie)", "Versuchsplanung (Serienläufe)",
                                           "Diseño de experimentos (lotes)", "Plan d'expériences (lots)"),
    "Pin result for comparison": ("Fixează rezultatul pentru comparație", "Ergebnis zum Vergleich anheften",
                                  "Fijar resultado para comparar", "Épingler le résultat pour comparer"),
    "Compare with pinned result": ("Compară cu rezultatul fixat", "Mit angeheftetem Ergebnis vergleichen",
                                   "Comparar con el resultado fijado", "Comparer avec le résultat épinglé"),
    "Compare two project files": ("Compară două proiecte", "Zwei Projektdateien vergleichen", "Comparar dos proyectos",
                                  "Comparer deux projets"),
    "Grid convergence check": ("Verificarea convergenței rețelei", "Gitterkonvergenz prüfen", "Convergencia de malla",
                               "Convergence du maillage"),
    "Use Instant Aero Engine": ("Folosește motorul Instant", "Instant-Solver verwenden", "Usar el motor Instant",
                                "Utiliser le moteur Instant"),
    "Use OpenFOAM": ("Folosește OpenFOAM", "OpenFOAM verwenden", "Usar OpenFOAM", "Utiliser OpenFOAM"),
    "Run on another computer (SSH)": ("Rulează pe alt calculator (SSH)", "Auf einem anderen Rechner ausführen (SSH)",
                                      "Ejecutar en otro ordenador (SSH)", "Exécuter sur un autre ordinateur (SSH)"),
    "Airfoil analysis (panel method)": ("Analiza profilului (metoda panourilor)", "Profilanalyse (Panelverfahren)",
                                        "Análisis de perfil (método de paneles)", "Analyse de profil (méthode des panneaux)"),
    "Airfoil database (UIUC)": ("Baza de date de profile (UIUC)", "Profildatenbank (UIUC)", "Base de datos de perfiles (UIUC)",
                                "Base de profils (UIUC)"),
    "Aircraft design (sizing, stability, performance)": ("Proiectare avion (dimensionare, stabilitate, performanțe)",
                                                         "Flugzeugentwurf (Auslegung, Stabilität, Leistung)",
                                                         "Diseño de aeronaves (dimensionado, estabilidad, prestaciones)",
                                                         "Conception d'avion (dimensionnement, stabilité, performances)"),
    "Wing analysis (lifting line)": ("Analiza aripii (linia portantă)", "Flügelanalyse (Traglinie)", "Análisis del ala (línea sustentadora)",
                                     "Analyse de l'aile (ligne portante)"),
    "Propeller analysis (BEM)": ("Analiza elicei (BEM)", "Propelleranalyse (BEM)", "Análisis de hélice (BEM)", "Analyse d'hélice (BEM)"),
    "Weight and balance": ("Masă și centraj", "Masse und Schwerpunkt", "Peso y centrado", "Masse et centrage"),
    "Scripting console (Python)": ("Consolă de scripturi (Python)", "Skriptkonsole (Python)", "Consola de scripts (Python)",
                                   "Console de scripts (Python)"),
    "Performance (where the time goes)": ("Performanță (unde se duce timpul)", "Leistung (wo die Zeit bleibt)",
                                          "Rendimiento (dónde se va el tiempo)", "Performances (où passe le temps)"),
    "Plugins": ("Pluginuri", "Plugins", "Complementos", "Extensions"),
    "Open plugins folder": ("Deschide dosarul de pluginuri", "Plugin-Ordner öffnen", "Abrir carpeta de complementos",
                            "Ouvrir le dossier des extensions"),
    "Loaded plugins": ("Pluginuri încărcate", "Geladene Plugins", "Complementos cargados", "Extensions chargées"),
    "Wind turbine (power curve, annual energy)": ("Turbină eoliană (curba de putere, energie anuală)",
                                                  "Windturbine (Leistungskurve, Jahresenergie)",
                                                  "Aerogenerador (curva de potencia, energía anual)",
                                                  "Éolienne (courbe de puissance, énergie annuelle)"),
    "Rotorcraft (hover, forward flight, autorotation)": ("Giravion (staționar, zbor înainte, autorotație)",
                                                         "Drehflügler (Schwebeflug, Vorwärtsflug, Autorotation)",
                                                         "Helicópteros (vuelo estacionario, avance, autorrotación)",
                                                         "Voilure tournante (stationnaire, translation, autorotation)"),
    "Transonic airfoil (shocks, drag rise)": ("Profil transonic (unde de șoc, creșterea rezistenței)",
                                              "Transsonisches Profil (Stöße, Widerstandsanstieg)",
                                              "Perfil transónico (ondas de choque, aumento de resistencia)",
                                              "Profil transsonique (chocs, montée de traînée)"),
    "Propeller and rotor noise": ("Zgomotul elicei și rotorului", "Propeller- und Rotorlärm", "Ruido de hélices y rotores",
                                  "Bruit d'hélice et de rotor"),
    "Airfoil icing": ("Givrarea profilului", "Profilvereisung", "Engelamiento del perfil", "Givrage du profil"),
    "Aerodynamic heating (skin temperature)": ("Încălzire aerodinamică (temperatura învelișului)",
                                               "Aerodynamische Aufheizung (Hauttemperatur)",
                                               "Calentamiento aerodinámico (temperatura de revestimiento)",
                                               "Échauffement aérodynamique (température de peau)"),
    "Drone / eVTOL sizing": ("Dimensionare dronă / eVTOL", "Drohnen-/eVTOL-Auslegung", "Dimensionado de drones / eVTOL",
                             "Dimensionnement drone / eVTOL"),
    "Sailplane performance": ("Performanțele planorului", "Segelflugzeug-Leistung", "Prestaciones del planeador",
                              "Performances du planeur"),
    "Wing loads and static aeroelasticity": ("Sarcini pe aripă și aeroelasticitate statică", "Flügellasten und statische Aeroelastik",
                                             "Cargas del ala y aeroelasticidad estática", "Charges d'aile et aéroélasticité statique"),
    "Stability derivatives and flying qualities": ("Derivate de stabilitate și calități de zbor",
                                                   "Stabilitätsderivative und Flugeigenschaften",
                                                   "Derivadas de estabilidad y cualidades de vuelo",
                                                   "Dérivées de stabilité et qualités de vol"),
    "Parametric aircraft builder (and AVL / XFLR5 / SU2 export)": ("Constructor parametric de avion (export AVL / XFLR5 / SU2)",
                                                                   "Parametrischer Flugzeugbaukasten (Export AVL / XFLR5 / SU2)",
                                                                   "Constructor paramétrico de aeronaves (exportar AVL / XFLR5 / SU2)",
                                                                   "Constructeur paramétrique d'avion (export AVL / XFLR5 / SU2)"),
    "Fit a measured polar": ("Ajustează o polară măsurată", "Gemessene Polare anpassen", "Ajustar una polar medida",
                             "Ajuster une polaire mesurée"),
    "Help and shortcuts": ("Ajutor și scurtături", "Hilfe und Tastenkürzel", "Ayuda y atajos", "Aide et raccourcis"),
    "Guide (what everything means)": ("Ghid (ce înseamnă totul)", "Leitfaden (was alles bedeutet)", "Guía (qué significa todo)",
                                      "Guide (ce que tout signifie)"),
    "Take the tour": ("Turul ghidat", "Rundgang starten", "Hacer el recorrido", "Visite guidée"),
    "Tutorials": ("Tutoriale", "Tutorials", "Tutoriales", "Tutoriels"),
    "Validation report": ("Raport de validare", "Validierungsbericht", "Informe de validación", "Rapport de validation"),
    "Open log folder": ("Deschide dosarul de jurnale", "Protokollordner öffnen", "Abrir carpeta de registros",
                        "Ouvrir le dossier des journaux"),
    "Check for updates": ("Caută actualizări", "Nach Updates suchen", "Buscar actualizaciones", "Rechercher des mises à jour"),
    "Report a problem": ("Raportează o problemă", "Problem melden", "Informar de un problema", "Signaler un problème"),
}

_INDEX = {"ro": 0, "de": 1, "es": 2, "fr": 3}


def current_language() -> str:
    try:
        from PySide6.QtCore import QSettings

        from config.settings import APP_NAME, ORG_NAME

        lang = str(QSettings(ORG_NAME, APP_NAME).value("ui/language", "en") or "en")
        return lang if lang in LANGUAGES else "en"
    except Exception:  # noqa: BLE001
        return "en"


def translate(text: str, lang: Optional[str] = None) -> str:
    """``text`` in ``lang`` (keeps a leading & mnemonic and a trailing ellipsis); unchanged when unknown."""
    lang = lang or current_language()
    if lang == "en" or lang not in _INDEX:
        return text
    amp = text.startswith("&")
    core = text.replace("&", "")
    dots = core.endswith("…")
    key = core.rstrip("…").strip()
    hit = _T.get(key)
    if hit is None:
        return text
    out = hit[_INDEX[lang]]
    return ("&" if amp else "") + out + ("…" if dots else "")


def translate_menus(menubar, lang: Optional[str] = None) -> int:
    """Translate every menu title and command in ``menubar``; returns how many were translated."""
    lang = lang or current_language()
    if lang == "en":
        return 0
    n = 0
    stack = list(menubar.actions())
    while stack:
        act = stack.pop()
        new = translate(act.text(), lang)
        if new != act.text():
            act.setText(new)
            n += 1
        if act.menu() is not None:
            stack.extend(act.menu().actions())
    return n
