from math import cos, inf, pi
import os
import tkinter as tk
from satlight import geometryBuilder


theta_x = 0
theta_y = 0
theta_z = 0
vertex_list = []
normal_list = []
normal_index = []
faces = []
x_range = [0, 0]
y_range = [0, 0]
z_range = [0, 0]
window_size = 750
current_pos = [0, 0]
mousexz = [0, 0]
priordeltas = [0, 0]
deltax = 0
deltay = 0
deltaz = 0
zoom = 1
shift = [0, 0]
shift_clicked_pos = [0, 0]
total_shift = [0, 0]
shift_delta_x = 0
shift_delta_z = 0
rgb_list = []
rgb_index = []

component_type = [] #1 subassembly     2 prism     3 parabola       0 errors        code*10 for deleted
subassembly_path = []
subassembly_name = []
component_settings = []
type_settings = []


#initalise renderer window
root = tk.Tk()
root.title("model render")
root.geometry(str(window_size) + "x" + str(window_size) + "+500+0")
canvas = tk.Canvas(root, height = window_size, width = window_size, bg="black")

canvas.pack()

#initialise UI window
UI = tk.Tk()
UI.title("UI")
UI.geometry("500x" + str(window_size) + "+0+0")


def parallax_correction(vertex):
    #scales x and z coordinates based on y depth
    #returns 2d vector for rendering on the screen

    x = vertex[0]
    y = vertex[1]
    z = vertex[2]

    #scaling
    try:
        scale = 1/y
    except:
        scale = inf

    x_corrected = x * scale
    z_corrected = z * scale

    display_vector = [x_corrected, z_corrected]
    return display_vector


def read_config(): #read the cofig file into variables
    global component_settings
    global type_settings
    global component_type
    global component_list
    global component_menu
    global component_number

    #reset config variables
    type_settings = []
    component_settings = []
    component_type = []
    component_list = []

    #open config file
    input_filepath = path_in.get()
    input_name = name_in.get()
    config_name = input_filepath + "\\" + input_name + "_config.txt"

    with open(config_name) as file:
        lines = file.readlines()
        for i in range(len(lines)):
            line = lines[i]

            if "ts " in line: #setting containing information about the shape
                splitline1 = line.split("(")
                splitline2 = splitline1[1].split(")")
                setting = splitline2[0].split(",")
                formatted = []
                for j in range(len(setting)):
                    formatted.append(eval(setting[j]))
                try:
                    full_format = (formatted[0], formatted[1], formatted[2], formatted[3], formatted[4], formatted[5], formatted[6], formatted[7])
                except:
                    try:
                        full_format = (formatted[0], formatted[1], formatted[2], formatted[3], formatted[4], formatted[5])
                    except:
                        full_format = (formatted[0], formatted[1])
                type_settings.append(full_format)

            elif "cs " in line: #setting containing scaling, position, and rotation data
                splitline1 = line.split("(")
                splitline2 = splitline1[1].split(")")
                setting = splitline2[0].split(",")
                formatted = []
                for j in range(len(setting)):
                    formatted.append(eval(setting[j]))
                full_format = (formatted[0], formatted[1], formatted[2], formatted[3], formatted[4], formatted[5], formatted[6], formatted[7], formatted[8])
                component_settings.append(full_format)

            elif "ct " in line: #contains object type code
                splitline = line.split("ct ")
                splitline2 = splitline[1].split('\n')
                component_type.append(int(splitline2[0]))

            elif "cl " in line: #name to be used in drop down menu
                splitline = line.split("cl ")
                component_list.append(splitline[1])

    #remakes dropdown menu
    component_menu.destroy()
    component_menu = tk.OptionMenu(UI, component_number, *component_list)
    component_menu.place(x = 5, y = 120)

def load_model(file):
    #loads data from input file

    global x_range 
    global y_range
    global z_range
    global vertex_list
    global normal_list
    global normal_index
    global faces
    global rgb_list
    global rgb_index

    #reads out the config, pass if it does not exist stops crashes on loading of obj files
    try:
        read_config()
    except:
        pass

    x_range = [0, 0]
    y_range = [0, 0]
    z_range = [0, 0]
    material_count = 0

    with open(file) as f:

        vertex_list = []
        face_list = []
        normal_list = []
        normal_index = []
        rgb_list = []
        rgb_index = []

        
        lines = f.readlines()

        for line in lines:

            #vertecies
            if line.find('v ') != -1:

                space_count = 0
                digit = ""
                coords = []

                for char in line:

                    if char == ' ' or char == "\n":

                        space_count += 1
                        try: #adds point to vertex 
                            coords.append(float(digit))
                            digit = ""
                        except:
                            pass
                    elif space_count > 0: #character is part of the vertex
                        try:
                            digit += str(int(char))
                        except:
                            if char == '.':
                                digit += char
                            elif char == '-':
                                digit += char
                            elif char == 'e':
                                digit += char

                x = float(coords[0])
                y = float(coords[1])
                z = float(coords[2])

                #finds max and min values in each direction to create bounding box
                if x > x_range[0]:
                    x_range[0] = x
                elif x < x_range[1]:
                    x_range[1] = x

                if y > y_range[0]:
                    y_range[0] = y
                elif y < y_range[1]:
                    y_range[1] = y

                if z > z_range[0]:
                    z_range[0] = z
                elif z < z_range[1]:
                    z_range[1] = z

                vertex = (x, y, z)

                #adds to list
                vertex_list.extend([vertex])

            #normals
            elif line.find('vn ') != -1:

                normal = []
                digit = ''
                space_count = 0

                for char in line:
                    if char == ' ' or char == '\n':
                        space_count += 1
                        try: #saves normal point
                            normal.append(float(digit))
                            digit = ""
                        except:
                            pass

                    elif space_count > 0: #character is part of normal
                        try:
                            digit += str(int(char))
                        except:
                            if char == '.':
                                digit += char
                            elif char == '-':
                                digit += char
                            elif char == 'e':
                                digit += char

                normal_list.append(normal)


            #faces
            elif line.find("f ") != -1:

                
                space_count = 0
                index_location = 0
                face = ""
                normal_pointer = ""
                corners = []

                for char in line:

                    if char == " " or char == '\n':

                        try: #adds corner vertex reference
                            corners.append(float(face))
                            face = ""
                        except:
                            pass
                        index_location = 0
                        space_count += 1

                    elif char == "/":

                        index_location += 1

                    elif index_location == 0 and space_count != 0: #adds 'f' type code
                        face += char

                    elif index_location == 2 and space_count == 1: # reads first normal in the list - should all be the same for one face
                        normal_pointer += char


                face_list.extend([corners])
                normal_index.append(int(normal_pointer))
                rgb_index.append(material_count)

            #material
            elif line.find("usemtl ") != -1:
                material_name = line.split(" ", 1)[1]
                rgb = []
                material_info = ''
                lib = file.split(".", 1)[0] + ".mtl"

                with open(lib) as libfile:
                    lines = libfile.readlines()
                    line_count = 0
                    for line in lines:
                        if line.find(material_name) != -1:

                            #reads rgb from 'kd' line in mtl
                            material_info = lines[line_count + 3]
                            r = float(material_info.split(" ", 3)[1])
                            g = float(material_info.split(" ", 3)[2])
                            b = float(material_info.split(" ", 3)[3])
                            rgb.append(r)
                            rgb.append(g)
                            rgb.append(b)
                            rgb_list.append(rgb)
                            material_count += 1
                            break
                        line_count += 1


    return vertex_list, face_list

def dot_product(vec1, vec2):
    #returns dot product of 2 input vectors
    dot = vec1[0] * vec2[0] + vec1[1] * vec2[1] + vec1[2] * vec2[2]
    return dot



def hex_generator(illumination, colour):
    #calculates hex code for a face based off illumination and material colour

    value = illumination * 255
    if value > 128:
        #clamps bright values to reduce harsh colours
        value = round(value - ((value - 128) / 10))
    else:
        #clamps dark values to increase visability
        value = round(value + ((128 - value) / 7))

    #convert to hex
    rdigit = str(hex(round(colour[0] * value)))[2:]
    gdigit = str(hex(round(colour[1] * value)))[2:]
    bdigit = str(hex(round(colour[2] * value)))[2:]

    #formatting
    if len(rdigit) == 1:
        rdigit = "0" + rdigit
    if len(gdigit) == 1:
        gdigit = "0" + gdigit
    if len(bdigit) == 1:
        bdigit = "0" + bdigit

    hexcode = "#" + rdigit + gdigit + bdigit
    return hexcode


def draw_points():
    #renders the model

    global theta_x
    global theta_y
    global theta_z
    global vertex_list
    global normal_index
    global normal_list
    global faces
    global x_range
    global y_range
    global z_range
    global current_pos
    global zoom
    global shift
    global rgb_list
    global rgb_index

    #depth
    scale = 1000 * zoom
    distance = 2

    drawn_points = []
    mean_depth = []
    mean_depth_index = []
    corrected_vertex = []
    canvas.delete('all')

    #bounding box
    x_size = (abs(x_range[0]) + abs(x_range[1])) / 2
    y_size = (abs(y_range[0]) + abs(y_range[1])) / 2
    z_size = (abs(z_range[0]) + abs(z_range[1])) / 2

    x_centre = x_range[0] - x_size
    y_centre = y_range[0] - y_size
    z_centre = z_range[0] - z_size

    largest_scale = 0

    #finds largest scale size
    if x_size >= y_size and x_size >= z_size:

        largest_scale = x_size

    elif y_size >= x_size and y_size >= z_size:

        largest_scale = y_size

    elif z_size >= y_size and z_size >= x_size:

        largest_scale = z_size


    render_type = render_config.get() #faces, edges, or vertecies


    #calculates 2d points to render
    for i in range(len(vertex_list)):

        vertex = vertex_list[i]      

        #rotations
        if theta_x != 0:
            vertex = geometryBuilder.x_rotation(theta_x,vertex)
        if theta_y != 0:
            vertex = geometryBuilder.y_rotation(theta_y, vertex)
        if theta_z != 0:
            vertex = geometryBuilder.z_rotation(theta_z,vertex)

        #inverts x axis for parity with blender defaults
        vertex = (-vertex[0], vertex[1], vertex[2])

        y = vertex[1] + distance / 2 + distance * 2 * largest_scale

        #3d vector with correct depth scaling - used for face render order
        corrected_vertex.append(vertex)

        x = (vertex[0] + x_centre) * scale + shift[0]
        z = (vertex[2] - z_centre) * scale + shift[1]

        vertex = [x,y,z]
        
        #converts to 2d vertex for rendering
        display_vertex = parallax_correction(vertex)

        display_vertex[0] += window_size / 2
        display_vertex[1] += window_size / 2
        drawn_points.append(display_vertex)

        #render vertecies
        if render_type == 1:
            canvas.create_line(display_vertex[0], display_vertex[1], display_vertex[0] + 1, display_vertex[1] + 1, fill = "red", width=2)
        
    #render edges
    if render_type == 2:
        for j in range(len(faces)):

            lines = faces[j]

            #draws line between vertecies in the order given in the face indices
            for k in range(len(lines) - 1):
                pos1 = int(lines[k]) - 1
                pos2 = int(lines[k + 1]) - 1
                coord1 = drawn_points[pos1]
                coord2 = drawn_points[pos2]
                canvas.create_line(coord1[0], coord1[1], coord2[0], coord2[1], fill = "blue", width = 2)

                #draws final line between first and last vertex
                if k == (len(lines) - 2):
                    pos0 = int(lines[0]) - 1
                    coord1 = drawn_points[pos0]
                    canvas.create_line(coord1[0], coord1[1], coord2[0], coord2[1], fill = "blue", width = 2)

    #render faces
    if render_type == 3:
        #find depth
        direction_list = []

        for k in range(len(faces)):

            lines = faces[k]

            normal = normal_list[normal_index[k] - 1]

            #rotations
            if theta_x != 0:
                normal = geometryBuilder.x_rotation(theta_x, normal)
            if theta_y != 0:
                normal = geometryBuilder.y_rotation(theta_y, normal)
            if theta_z != 0:
                normal = geometryBuilder.z_rotation(theta_z, normal)

            #calculates how much the normal points towards the viewer
            direction = dot_product(normal, [0, -1, 0])
            direction_list.append(direction)

            if direction > 0: #points towards viewer
                #calculates the depth of the geometric centre of the face

                mean_depth_index.append(k)

                if len(lines) == 3: #triangles
                    coords1 = corrected_vertex[int(lines[0])-1]
                    coords2 = corrected_vertex[int(lines[1])-1]
                    coords3 = corrected_vertex[int(lines[2])-1]

                    mean_depth.append((coords1[1] + coords2[1] + coords3[1]) / 3)

                elif len(lines) == 4: #quadrilaterals
                    coords1 = corrected_vertex[int(lines[0])-1]
                    coords2 = corrected_vertex[int(lines[1])-1]
                    coords3 = corrected_vertex[int(lines[2])-1]
                    coords4 = corrected_vertex[int(lines[3])-1]

                    mean_depth.append((coords1[1] + coords2[1] + coords3[1] + coords4[1]) / 4)

        #order depths, reorder indexes in the same way 
        try:
            mean_depth, mean_depth_index = zip(*sorted(zip(mean_depth, mean_depth_index)))
        except:
            pass

        furthest = len(mean_depth_index)

        #draws faces
        for j in range(furthest):
        
            #furthest to closest
            face_index = mean_depth_index[furthest - j - 1]
            lines = faces[face_index]

            #refereces rgb values
            material_type = rgb_index[face_index]
            try:
                colour = rgb_list[material_type - 1]
            except:
                colour = [1, 1, 1]
            
            #gets direction and calculates colour
            direction = direction_list[face_index]
            shade = hex_generator(direction, colour)

            if len(lines) == 3: #draw triangle
                coords1 = drawn_points[int(lines[0])-1]
                coords2 = drawn_points[int(lines[1])-1]
                coords3 = drawn_points[int(lines[2])-1]
                canvas.create_polygon(coords1[0],coords1[1], coords2[0],coords2[1], coords3[0],coords3[1],fill=shade)
            elif len(lines) == 4: #draw quadrilateral
                coords1 = drawn_points[int(lines[0])-1]
                coords2 = drawn_points[int(lines[1])-1]
                coords3 = drawn_points[int(lines[2])-1]
                coords4 = drawn_points[int(lines[3])-1]
                canvas.create_polygon(coords1[0],coords1[1], coords2[0],coords2[1], coords3[0],coords3[1], coords4[0],coords4[1],fill=shade)

    #draw axes
    for i in range(3): #vector in each direction length 100 pixels
        vertex = [0, 0, 0]
        vertex[i] = 100

        #rotations
        if theta_x != 0:
            vertex = geometryBuilder.x_rotation(-theta_x,vertex)
        if theta_y != 0:
            vertex = geometryBuilder.y_rotation(theta_y, vertex)
        if theta_z != 0:
            vertex = geometryBuilder.z_rotation(-theta_z,vertex)
        
        #translation to top right
        y = vertex[1]
        x = (vertex[0] + 625)
        z = (- vertex[2] + 125)

        vertex=[x, y, z]
        
        #axes colours
        if i == 0:
            axis_colour = "red"
        elif i == 1:
            axis_colour = "green"
        elif i == 2:
            axis_colour = "blue"

        #draw axes
        canvas.create_line(625, 125, vertex[0], vertex[2], fill = axis_colour)



def next_frame():
    #schedules frames

    draw_points()
    canvas.after(50, next_frame)


def model_rotation(x_angle = 0, y_angle = 0, z_angle = 0):
    #global rotations - not reachable from UI 
    global vertex_list

    for i in range(len(vertex_list)):

        vertex = vertex_list[i]

        if x_angle != 0:
            vertex = geometryBuilder.x_rotation(x_angle,vertex)
        if y_angle != 0: 
            vertex = geometryBuilder.y_rotation(y_angle,vertex)
        if z_angle != 0: 
            vertex = geometryBuilder.z_rotation(z_angle,vertex)

        vertex_list[i] = vertex

#mouse rotation
def rotations(event):
    #rotates the rendered view based on mouse inputs
    global current_pos
    global theta_x
    global theta_y
    global theta_z
    global mousexz
    global priordeltas
    global deltax
    global deltaz
    global deltay

    #gets mouse position
    current_pos = [event.x, event.y]

    #bounds z angle to 0-4 to identify which direction viewer is facing
    normalised_theta_z = theta_z
    while normalised_theta_z > 360:
        normalised_theta_z -= 360
    while normalised_theta_z < 0:
        normalised_theta_z += 360
    normalised_theta_z /= 90

    #z rotation
    deltaz = - current_pos[0] + mousexz[0] + priordeltas[0]

    #rotates view in a direction dependant on which angle the view is facing
    #x rotation
    if normalised_theta_z >= 1 and normalised_theta_z < 3:
        deltax = current_pos[1] - mousexz[1] + priordeltas[1]
    else:
        deltax = - current_pos[1] + mousexz[1] + priordeltas[1]

    #y rotation
    if normalised_theta_z >= 0 and normalised_theta_z < 2:
        deltay = current_pos[1] - mousexz[1] + priordeltas[1]
    elif normalised_theta_z >= 2 and normalised_theta_z < 4:
        deltay = - current_pos[1] + mousexz[1] + priordeltas[1]

    #calculates how much each side is viewed
    side_ratio = abs(cos(2* pi* theta_z / 360))

    #rotates view based on mouse inputs and current view angle
    theta_x = deltax * side_ratio / 3
    theta_y = deltay * (1 - side_ratio) / 3
    theta_z = deltaz / 3
       

def button_up(event):
    #middle click ends
    #tracks final position of rotations
    global priordeltas
    global deltax
    global deltaz

    priordeltas = [deltaz, deltax]

def button_down(event):
    #middle click starts
    #tracks initial position of rotation
    global mousexz
    mousexz[0] = event.x
    mousexz[1] = event.y

def zoomin(event):
    #calculates zoom level based on scroll input
    global zoom
    zoom += event.delta * zoom / (120 * 8)
    if zoom < 0:
        zoom = 0

def shift_model(event):
    #moves the model across the screen with left mouse 
    global shift
    global shift_clicked_pos
    global total_shift
    global shift_delta_x
    global shift_delta_z
    global zoom

    shift_pos = [event.x, event.y]
    shift_delta_x = (shift_pos[0] - shift_clicked_pos[0]) * 5 * zoom
    shift_delta_z = (shift_pos[1] - shift_clicked_pos[1]) * 5 * zoom
    #tracks current shift position
    shift = [shift_delta_x + total_shift[0], shift_delta_z + total_shift[1]]


def shift_clicked(event):
    #left click starts
    #marks initial position
    global shift_clicked_pos

    shift_clicked_pos = [event.x, event.y]

def shift_released(event):
    #left click ends
    #tracks total shift
    global total_shift
    global shift
    global shift_delta_x
    global shift_delta_z

    total_shift[0] += shift_delta_x
    total_shift[1] += shift_delta_z

#binds mouse buttons to commands
canvas.bind("<B2-Motion>", rotations)
canvas.bind("<ButtonRelease-2>", button_up)
canvas.bind("<ButtonPress-2>", button_down)
canvas.bind("<MouseWheel>", zoomin)
canvas.bind("<B1-Motion>", shift_model)
canvas.bind("<ButtonPress-1>", shift_clicked)
canvas.bind("<ButtonRelease-1>", shift_released)


#UI functions
def close_app():
    #close button
    save_config_file()
    root.destroy()
    UI.destroy()

def update_model():
    #load file button
    #loads the model from the file
    global vertex_list
    global faces

    input_filepath = path_in.get()
    input_name = name_in.get()

    try: #load file
        vertex_list, faces = load_model(input_filepath + "\\" + input_name + ".obj")
        model_rotation(x_angle = 0, y_angle = 0)
       
    except: #file doesnt exist
        popup = tk.Toplevel()
        popup.title("Error")
        popup.geometry("250x100+500+300")
        tk.Label(popup, text="Error: No file with this address").place(x=40,y=35)

def home():
    #home button
    #resets the view to origional position - 0,0,0 facing 0,1,0 no rotations
    global theta_x
    global theta_y
    global theta_z
    global priordeltas
    global zoom
    global shift
    global total_shift

    priordeltas = [0, 0]
    theta_x = 0
    theta_y = 0
    theta_z = 0
    zoom = 1
    shift = [0, 0]
    total_shift = [0, 0]


def save_config_file(): #writes variables to the config file

    global component_settings
    global type_settings
    global component_type
    global component_list

    #creates the config file, deletes and remakes if already exists
    input_filepath = path_in.get()
    input_name = name_in.get()
    config_name = input_filepath + "\\" + input_name + "_config.txt"

    with open(config_name, 'w') as file:
        
        file.write("#basic settings\n") # geometry type specific info
        for i in range(len(type_settings)):
            text = "ts " + str(type_settings[i]) + "\n"
            file.write(text)
        file.write("\n")

        file.write("#advanced settings\n") # scales, positions, rotations
        for i in range(len(component_settings)):
            text = "cs " + str(component_settings[i]) + "\n"
            file.write(text)
        file.write("\n")

        file.write("#type setting\n") # what type of geometry object
        for i in range(len(component_type)):
            text = "ct " + str(component_type[i]) + "\n"
            file.write(text)
        file.write("\n")

        file.write("#names\n") # names
        for i in range(len(component_list)):
            text = "cl " + str(component_list[i])
            file.write(text)
        file.write("\n")

        
def create_geometry():
    #adds each geometry feature to the obj file using geometryBuilder
    global component_list
    global component_type
    global type_settings
    global component_settings

    #saves the config before creating geometry - ensures displayed geometry is saved 
    save_config_file()

    input_filepath = path_in.get()
    input_name = name_in.get()
    try: #initialise files
        geometryBuilder.setup(input_filepath, input_name)
    

        for i in range(len(component_list)):

            setting = component_settings[i]
            typesetting = type_settings[i]

            if component_type[i] == 1: #import obj
            
                try:
                    geometryBuilder.import_model(typesetting[0], typesetting[1], scale = setting[0], x_offset = setting[3], y_offset = setting[4], z_offset = setting[5] , x_angle = setting[6], y_angle = setting[7], z_angle = setting[8])
                except:
                    popup = tk.Toplevel()
                    popup.title("Error")
                    popup.geometry("250x100+500+300")
                    try: #no file with this name 
                        tk.Label(popup, text="Error: Missing component " + str(typesetting[0])).place(x=40,y=35)
                    except: #name not entered
                        tk.Label(popup, text="Error: Missing component").place(x=40,y=35)


            elif component_type[i] == 2: #generate prism

                try:
                    geometryBuilder.prism_geometry(name = typesetting[0], side_count = typesetting[1], radius = typesetting[2], height = typesetting[3], taper = typesetting[4], is_hollow = typesetting[5], wall_thickness = typesetting[6], material = typesetting[7], x_scale = setting[0], y_scale = setting[1], z_scale = setting[2], x_offset = setting[3], y_offset = setting[4], z_offset = setting[5] , x_angle = setting[6], y_angle = setting[7], z_angle = setting[8])
                except: #prism generation error
                    popup = tk.Toplevel()
                    popup.title("Error")
                    popup.geometry("250x100+500+300")
                    tk.Label(popup, text="Error: Prism generation error: " + str(typesetting[0])).place(x=40,y=35)


            elif component_type[i] == 3: #generate parabola

                try:
                    geometryBuilder.parabola_geometry(name = typesetting[0], radius = typesetting[1], height = typesetting[2], segments = typesetting[3], fidelity = typesetting[4], material = typesetting[5], x_offset = setting[3], y_offset = setting[4], z_offset = setting[5] , x_angle = setting[6], y_angle = setting[7], z_angle = setting[8])
                except: #parabola generation error
                    popup = tk.Toplevel()
                    popup.title("Error")
                    popup.geometry("250x100+500+300")
                    tk.Label(popup, text="Error: Parabola generation error" + str(typesetting[0])).place(x=40,y=35)


    except: #initialisation error
        popup = tk.Toplevel()
        popup.title("Error")
        popup.geometry("250x100+500+300")
        tk.Label(popup, text="Error: Enter a valid filepath ").place(x=40,y=35)

    #reloads the save file
    update_model()

def update_list(name):
    #adds new components to the part menu
        
    global component_list
    global component_number
    global component_menu

    #adds component to the menu list
    current_length = len(component_list)
    component_list.append((str(current_length + 1) + "    " + name))
    #removes old menu
    component_menu.destroy()
    #adds new menu
    component_menu = tk.OptionMenu(UI, component_number, *component_list, command = load_component)
    component_menu.place(x = 5, y = 120)


def save_settings():
    #saves scale, translation, and rotation settings

    global component_settings

    #scale
    try:
        xscale = float(x_scale_input.get())
    except:
        xscale = 1
    try:
        yscale = float(y_scale_input.get())
    except:
        yscale = 1
    try:
        zscale = float(z_scale_input.get())
    except:
        zscale = 1

    #translations
    try:
        xoffset = -float(x_offset_input.get())
    except:
        xoffset = 0
    try:
        yoffset = float(y_offset_input.get())
    except:
        yoffset = 0
    try:
        zoffset = - float(z_offset_input.get())
    except:
        zoffset = 0

    #rotations
    try:
        xrotation = float(x_rotation_input.get())
    except:
        xrotation = 0
    try:
        yrotation = float(y_rotation_input.get())
    except:
        yrotation = 0
    try:
        zrotation = float(z_rotation_input.get())
    except:
        zrotation = 0

    #save to setting variable
    setting = (xscale, yscale, zscale, xoffset, yoffset, zoffset, xrotation, yrotation, zrotation)
    component_settings.append(setting)


def add_subassembly():
    #saves subassembly information

    global component_type
    global type_settings

    #adds component to part list
    name = str(add_name.get())
    update_list(name)
    #saves scale, translation, and rotation
    save_settings()

    #indentified as a subassembly
    component_type.append(1)

    #saves file information
    try:
        subname = str(add_name.get())
    except:
        subname = "<insert name>"
    try:
        subfile = str(add_file.get())
    except:
        subfile = "<no file>"

    setting = (subname, subfile)
    type_settings.append(setting)
  

def clear_boxes():
    #removes text from all component input boxes
    global component_number
    global component_list
    global material

    #settings
    x_scale_input.delete(0, tk.END)
    y_scale_input.delete(0, tk.END)
    z_scale_input.delete(0, tk.END)
    x_offset_input.delete(0, tk.END)
    y_offset_input.delete(0, tk.END)
    z_offset_input.delete(0, tk.END)
    x_rotation_input.delete(0, tk.END)
    y_rotation_input.delete(0, tk.END)
    z_rotation_input.delete(0, tk.END)

    #subassembly
    add_file.delete(0, tk.END)
    add_name.delete(0, tk.END)

    #prism
    prism_name_entry.delete(0, tk.END)
    side_count_entry.delete(0, tk.END)
    prism_radius_entry.delete(0, tk.END)
    prism_height_entry.delete(0, tk.END)
    taper_entry.delete(0, tk.END)
    hollow_check.deselect()
    wall_thickness_entry.delete(0, tk.END)

    #parabola
    dish_name_entry.delete(0, tk.END)
    dish_radius_entry.delete(0, tk.END)
    dish_height_entry.delete(0, tk.END)
    dish_segments_entry.delete(0, tk.END)
    dish_fidelity_entry.delete(0, tk.END)

    #part menu
    component_number.set("Select a component")
    #material menu
    material.set("Select a material")

def load_component(selected_name):
    #load selected components settings

    global component_number
    global component_type
    global component_settings
    global ishollow
    global material
    global material_list

    #clears all inputs
    clear_boxes()

    #identifies selected part
    selected = selected_name
    component_number.set(selected_name)
    item_id = ""
    
    for char in selected:
        try:
            item_id += str(int(char))
        except:
            break

    try:
        id_num = int(item_id) - 1
        type_id = component_type[id_num]
    except:
        type_id = 0

    #loads part settings
    setting = component_settings[id_num]

    #deleted components id numbers are multiplied by 10 so will not be generated in the file, but settings can still be retrieved and recovered
    if type_id > 9:
        type_id /= 10

    #writes scale settings
    x_scale_input.insert(0, setting[0])
    y_scale_input.insert(0, setting[1])
    z_scale_input.insert(0, setting[2])
    #writes translation setting
    x_offset_input.insert(0, -setting[3])
    y_offset_input.insert(0, setting[4])
    z_offset_input.insert(0, -setting[5])
    #writes rotation settings
    x_rotation_input.insert(0, setting[6])
    y_rotation_input.insert(0, setting[7])
    z_rotation_input.insert(0, setting[8])

    #loads part specific settings
    setting = type_settings[id_num]

    #writes part settings
    if type_id == 1: #subassembly

        add_file.insert(0, setting[1])
        add_name.insert(0, setting[0])
        material.set("Select a material")

    if type_id == 2: #prism
        
        prism_name_entry.insert(0, setting[0])
        side_count_entry.insert(0, setting[1])
        prism_radius_entry.insert(0, setting[2])
        prism_height_entry.insert(0, setting[3])
        taper_entry.insert(0, setting[4])
        hollow = setting[5]
        if hollow == True:
            hollow_check.select()
        else:
            hollow_check.deselect()
        wall_thickness_entry.insert(0, setting[6])
        material.set(setting[7])

    if type_id == 3: #parabola

        dish_name_entry.insert(0, setting[0])
        dish_radius_entry.insert(0, setting[1])
        dish_height_entry.insert(0, setting[2])
        dish_segments_entry.insert(0, setting[3])
        dish_fidelity_entry.insert(0, setting[4])
        material.set(setting[5])



def add_prism():
    #saves prism settings
    
    global component_type
    global type_settings
    global ishollow
    global material

    #gets name
    try:
        name = str(prism_name_entry.get())
    except:
        name = "<insert name>"

    #adds prism to part menu 
    update_list(name)
    
    save_settings()

    #identifies part as prism
    component_type.append(2)

    #reads prism settings
    try:
        sidecount = int(side_count_entry.get())
    except:
        sidecount = 4
    try:
        radius = float(prism_radius_entry.get())
    except:
        radius = 0.7071
    try:
        height = float(prism_height_entry.get())
    except:
        height = 1

    try:
        taper = float(taper_entry.get())
    except:
        taper = 1

    hollow = check_hollow()
    try:
        wallthickness = float(wall_thickness_entry.get())
    except:
        wallthickness = 0.1
    try:
        prism_material = material.get()
    except:
        prism_material = "MLI"

    #saves settings
    setting = (name, sidecount, radius, height, taper, hollow, wallthickness, prism_material)
    type_settings.append(setting)


def delete_component():
    #marks selected component as deleted - does not delete data
    
    global component_type
    global component_list
    global component_menu
    global component_number

    #identifies selected component
    selected = component_number.get()
    item_id = ""
    
    for char in selected:
        try:
            item_id += str(int(char))
        except:
            break

    try:
        #multiplies type identifing code by 10 - unrecognised code wont be added to obj file but part is recoverable
        id_num = int(item_id) - 1
        component_type[id_num] *= 10

        component_list[id_num] = selected + "    [DELETED]"

        #updates part menu
        component_menu.destroy()
        component_menu = tk.OptionMenu(UI, component_number, *component_list)
        component_menu.place(x = 5, y = 120)
    except: #no component selected
        pass


def add_dish():
    #saves parabola settings

    global component_type
    global type_settings
    global material

    #gets name
    try:
        name = str(dish_name_entry.get())
    except:
        name = "<insert name>"

    #updates part menu
    update_list(name)
    save_settings()
    
    #identifies part as parabola
    component_type.append(3)

    #reads settings
    try:
        radius = float(dish_radius_entry.get())
    except:
        radius = 1
    try:
        height = float(dish_height_entry.get())
    except:
        height = 1
    try:
        segments = int(dish_segments_entry.get())
    except:
        segments = 15
    try:
        fidelity = int(dish_fidelity_entry.get())
    except:
        fidelity = 36
    try:
        dish_material = material.get()
    except:
        dish_material = "Aluminium"

    #saves settings
    setting = (name, radius, height, segments, fidelity, dish_material)
    type_settings.append(setting)



def update_component():
    #updates saved settings
    
    global component_number
    global component_type
    global component_settings
    global type_settings
    global component_list
    global component_menu
    global material

    #identifies selected part
    selected = component_number.get()
    item_id = ""
    
    for char in selected:
        try:
            item_id += str(int(char))
        except:
            break

    try:
        id_num = int(item_id) - 1
        type_id = component_type[id_num]
    except:
        type_id = 0
    #recovers deleted parts
    if type_id > 9:
        type_id /= 10
        component_type[id_num] = type_id



    #reads scales
    try:
        xscale = float(x_scale_input.get())
    except:
        xscale = 1
    try:
        yscale = float(y_scale_input.get())
    except:
        yscale = 1
    try:
        zscale = float(z_scale_input.get())
    except:
        zscale = 1

    #reads translations
    try:
        xoffset = -float(x_offset_input.get())
    except:
        xoffset = 0
    try:
        yoffset = float(y_offset_input.get())
    except:
        yoffset = 0
    try:
        zoffset = -float(z_offset_input.get())
    except:
        zoffset = 0

    #reads rotations
    try:
        xrotation = float(x_rotation_input.get())
    except:
        xrotation = 0
    try:
        yrotation = float(y_rotation_input.get())
    except:
        yrotation = 0
    try:
        zrotation = float(z_rotation_input.get())
    except:
        zrotation = 0
    
    #saves new settings
    setting = (xscale, yscale, zscale, xoffset, yoffset, zoffset, xrotation, yrotation, zrotation)
    component_settings[id_num] = setting

    if type_id == 1:
        #saves subassembly settings

        try:
            subname = str(add_name.get())
        except:
            subname = "<insert name>"
        try:
            subfile = str(add_file.get())
        except:
            subfile = "<no file>"

        setting = (subname, subfile)
        type_settings[id_num] = setting

    if type_id == 2:
        #saves prism settings

        try:
            name = str(prism_name_entry.get())
        except:
            name = "<insert name>"
        try:
            sidecount = int(side_count_entry.get())
        except:
            sidecount = 4
        try:
            radius = float(prism_radius_entry.get())
        except:
            radius = 0.7071
        try:
            height = float(prism_height_entry.get())
        except:
            height = 1
        try:
            taper = float(taper_entry.get())
        except:
            taper = 1
        hollow = check_hollow()
        try:
            wallthickness = float(wall_thickness_entry.get())
        except:
            wallthickness = 0.1
        try:
            prism_material = material.get()
        except:
            prism_material = "MLI"


        setting = (name, sidecount, radius, height, taper, hollow, wallthickness, prism_material)
        type_settings[id_num] = setting

    if type_id == 3:
        #saves parabola settings

        try:
            name = str(dish_name_entry.get())
        except:
            name = "<insert name>"
        try:
            radius = float(dish_radius_entry.get())
        except:
            radius = 1
        try:
            height = float(dish_height_entry.get())
        except:
            height = 1
        try:
            segments = int(dish_segments_entry.get())
        except:
            segments = 15
        try:
            fidelity = int(dish_fidelity_entry.get())
        except:
            fidelity = 36
        try:
            dish_material = material.get()
        except:
            dish_material = "Aluminium"

        setting = (name, radius, height, segments, fidelity, dish_material)
        type_settings[id_num] = setting


    #updates part list
    component_list[id_num] = str(id_num + 1) + "    " + setting[0]

    component_menu.destroy()
    component_menu = tk.OptionMenu(UI, component_number, *component_list)
    component_menu.place(x = 5, y = 120)
    

def check_hollow():
    #reads checkbox for hollow prisms
    global ishollow
    hollow = ishollow.get()
    return hollow


def force_load_component():
    #loads components - load components occasionally stops working when selecting a part, starts working again after another part is added
    global component_number
    name = component_number.get()
    load_component(name)


#UI setup - adds all elements to the UI screen 

#close
tk.Button(UI, text="Close", width = 15, command = close_app).place(x = 200, y = window_size - 50)

#update
tk.Button(UI, text="Load file", width = 16, command = update_model).place(x = 175, y = 20)

#home
tk.Button(UI, text = "Reset view", width = 15, command = home).place(x = 340, y = 20)

#info
tk.Label(UI, text = "Save and load file",  font = ("Ariel", 10)).place(x = 5, y = 35)
tk.Label(UI, text = "All measurements in metres, all angles in degrees", font = ("Ariel", 9)).place(x = 5, y = 165)

#file entry
tk.Label(UI, text = "File path:").place(x = 5, y = 60)
path_in = tk.Entry(UI, width = 50)
path_in.place(x = 75, y = 62)

tk.Label(UI, text = "File name:").place(x = 5, y = 90)
name_in = tk.Entry(UI, width = 20)
name_in.place(x = 75, y = 92)

#generate
tk.Button(UI, text = "Generate geometry", width = 20, command = create_geometry).place(x = 340, y = window_size - 51)

#component list
component_number = tk.StringVar(UI)
component_number.set("Select a component")
component_list = []
component_menu = tk.OptionMenu(UI, component_number, component_list, command = load_component)
component_menu.config(width = 20)
component_menu.place(x = 5, y = 120)

tk.Button(UI, text = "Clear inputs", width = 15, command = clear_boxes).place(x = 210, y = 120)
tk.Button(UI, text = "Save edits to component", width = 21, command = update_component).place(x = 330, y = 120)
tk.Button(UI, text = "Delete selected component", width = 21, command = delete_component).place(x = 330, y = 150)

#scales translations and rotations
#scales
tk.Label(UI, text = "x scale:").place(x = 5, y = 190)
tk.Label(UI, text = "y scale:").place(x = 5, y = 220)
tk.Label(UI, text = "z scale:").place(x = 5, y = 250)

x_scale_input = tk.Entry(UI, width = 15)
x_scale_input.place(x = 55, y = 192)
y_scale_input = tk.Entry(UI, width = 15)
y_scale_input.place(x = 55, y = 222)
z_scale_input = tk.Entry(UI, width = 15)
z_scale_input.place(x = 55, y = 252)

#translations
tk.Label(UI, text = "x offset:").place(x = 165, y = 190)
tk.Label(UI, text = "y offset:").place(x = 165, y = 220)
tk.Label(UI, text = "z offset:").place(x = 165, y = 250)

x_offset_input = tk.Entry(UI, width = 15)
x_offset_input.place(x = 220, y = 192)
y_offset_input = tk.Entry(UI, width = 15)
y_offset_input.place(x = 220, y = 222)
z_offset_input = tk.Entry(UI, width = 15)
z_offset_input.place(x = 220, y = 252)

#rotations
tk.Label(UI, text = "x rotation:").place(x = 325, y = 190)
tk.Label(UI, text = "y rotation:").place(x = 325, y = 220)
tk.Label(UI, text = "z rotation:").place(x = 325, y = 250)

x_rotation_input = tk.Entry(UI, width = 15)
x_rotation_input.place(x = 390, y = 192)
y_rotation_input = tk.Entry(UI, width = 15)
y_rotation_input.place(x = 390, y = 222)
z_rotation_input = tk.Entry(UI, width = 15)
z_rotation_input.place(x = 390, y = 252)


#add subassembly
tk.Label(UI, text = "Add subassembly", font = ("Ariel", 12)).place(x = 5, y = 320)

tk.Label(UI, text = "File path:").place(x = 5, y = 350)
add_file = tk.Entry(UI, width = 50)
add_file.place(x = 75, y = 352)

tk.Label(UI, text = "File name:").place(x = 5, y = 380)
add_name = tk.Entry(UI, width = 20)
add_name.place(x = 75, y = 382)

tk.Button(UI, text = "Add subassembly", width = 20, command = add_subassembly).place(x = 340, y = 380)

tk.Label(UI, text = "Note: x scale acts as the overall scale factor for the inserted file").place(x = 140, y = 324)


#materials
material_list = []
#reads available materials from materialLibrary
lib = os.path.dirname(__file__) + "\\materialLibrary.txt"
with open(lib) as file:
    lines = file.readlines()
    for line in lines:
        if line.find("newmtl") != -1:
            mat = line.split(" ", 1)[1]
            material_list.append(mat)
#adds material list
tk.Label(UI, text = "Material: ").place(x = 5, y = 290)
material = tk.StringVar(UI)
material.set("Select a material")
material_menu = tk.OptionMenu(UI, material, *material_list)
material_menu.config(width = 20)
material_menu.place(x = 55, y = 285)


#add prism
tk.Label(UI, text = "Add prism", font = ("Ariel", 12)).place(x = 5, y = 415)
tk.Button(UI, text = "Add prism", width = 20, command = add_prism).place(x = 340, y = 535)

tk.Label(UI, text = "Name:").place(x = 5, y = 445)
prism_name_entry = tk.Entry(UI, width = 15)
prism_name_entry.place(x = 55, y = 447)

tk.Label(UI, text = "No. sides:").place(x = 5, y = 475)
side_count_entry = tk.Entry(UI, width = 13)
side_count_entry.place(x = 67, y = 477)

tk.Label(UI, text = "Radius:").place(x = 165, y = 475)
prism_radius_entry = tk.Entry(UI, width = 15)
prism_radius_entry.place(x = 215, y = 477)

tk.Label(UI, text = "Height:").place(x = 325, y = 475)
prism_height_entry = tk.Entry(UI, width = 15)
prism_height_entry.place(x = 375, y = 477)

tk.Label(UI, text = "Taper:").place(x = 5, y = 505)
taper_entry = tk.Entry(UI, width = 15)
taper_entry.place(x = 55, y = 507)

ishollow = tk.BooleanVar(UI)
tk.Label(UI, text = "Hollow:").place(x = 165, y = 505)
hollow_check = tk.Checkbutton(UI, variable = ishollow, command = check_hollow)
hollow_check.place(x = 215, y = 505)

tk.Label(UI, text = "Wall thickness:").place(x = 285, y = 505)
wall_thickness_entry = tk.Entry(UI, width = 15)
wall_thickness_entry.place(x = 375, y = 507)
 

#add dish
tk.Label(UI, text = "Add dish", font = ("Ariel", 12)).place(x = 5, y = 550)
tk.Button(UI, text = "Add dish", width = 20, command = add_dish).place(x = 340, y = 640)

tk.Label(UI, text = "Name:").place(x = 5, y = 580)
dish_name_entry = tk.Entry(UI, width = 15)
dish_name_entry.place(x = 55, y = 582)

tk.Label(UI, text = "Radius:").place(x = 5, y = 610)
dish_radius_entry = tk.Entry(UI, width = 15)
dish_radius_entry.place(x = 55, y = 612) 

tk.Label(UI, text = "Height:").place(x = 165, y = 610)
dish_height_entry = tk.Entry(UI, width = 15)
dish_height_entry.place(x = 215, y = 612)

tk.Label(UI, text = "Segements:").place(x = 5, y = 640)
dish_segments_entry = tk.Entry(UI, width = 12)
dish_segments_entry.place(x = 74, y = 642)

tk.Label(UI, text = "Fidelity:").place(x = 165, y = 640)
dish_fidelity_entry = tk.Entry(UI, width = 15)
dish_fidelity_entry.place(x = 215, y = 642)

#render options
render_config = tk.IntVar(UI, 3)
vertecies_select = tk.Radiobutton(UI, text = "Vertices", value = 1, variable = render_config)
vertecies_select.place(x = 5, y = 680)
edges_selected = tk.Radiobutton(UI, text = "Edges", value = 2, variable = render_config)
edges_selected.place(x = 5, y = 700)
faces_selected = tk.Radiobutton(UI, text = "Faces", value = 3, variable = render_config)
faces_selected.place(x = 5, y = 720)

#force load button
tk.Button(UI, text = "Load component", width = 15, command = force_load_component).place(x = 80, y = 700)


#starts renderer
next_frame()

#starts tk in the main run loop
tk.mainloop()
