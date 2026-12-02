# Routine to externally control paraview and automate the extraction of
# simulation output

from ..PythonicUtilities import programming_tools

from ..GraphUtilities.tool_box import paraview_scripts

########################################################################
#                           Frozen snapshots                           #
########################################################################

# Defines a function to call the frozen_snapshots function,as it must be
# ran externally using the pvpython interpreter of ParaView

def frozen_snapshots(input_fileName, field_name, input_path=None,
output_path=None, camera_position=None, color_map="Cool to Warm", 
output_imageFileName="plot.png", execution_rootPath=None, time=None,
time_step_index=None, camera_focal_point=None, camera_up_direction=None,
representation_type=None, legend_bar_position=None, legend_bar_length=
None, axes_color=None, size_in_pixels=None, get_attributes_render=None,
camera_parallel_scale=None, camera_rotation=None, legend_bar_font="latex",
legend_bar_font_file=None, zoom_factor=None, plot_x_axis=None, 
plot_y_axis=None, plot_z_axis=None, no_axes=None, component_to_plot=None,
resolution_ratio=None, transparent_background=None, 
LIBGL_ALWAYS_SOFTWARE=False, extra_execution_arguments=None,
python_interpreter="pvpython", warp_by_vector=None, warp_scale=None, 
glyph=None, glyph_scale=None, display_reference_configuration=True, clip=
None, clip_plane_origin=None, clip_plane_normal_vector=None,
set_camera_interactively=None, background_color=None, 
legend_bar_font_color=None, color_bar_min_value=None, 
color_bar_max_value=None, read_camera_settings_dictionary=None, 
clip_marker_size=None, legend_bar_visibility=None, clip_marker_color=
None, clip_type=None, list_of_markers=None, extract_surface=None, 
edges_color=None, edge_thickness=None,clip_box_origin=None, 
clip_box_lengths_vector=None, clip_keep_outside_of_box=None, 
clip_sphere_center=None, clip_sphere_radius=None, clip_first_axis=None, 
clip_second_axis=None, number_of_discrete_color_ranges=None, 
legend_bar_title=None):
    
    # Gets the path to the module where function LOCAL_frozenSnapshots is

    module_path = str(paraview_scripts.__file__)

    # Executes it as an external script
    
    programming_tools.script_executioner(module_path, python_interpreter=
    python_interpreter, function_name="LOCAL_frozenSnapshots", arguments_list=[
    input_fileName, field_name], keyword_argumentsDict={"input_path": 
    input_path, "output_path": output_path, "camera_position": 
    camera_position, "color_map": color_map, "output_imageFileName": 
    output_imageFileName, "time_step_index": time_step_index, "time": 
    time, "camera_focal_point": camera_focal_point, "camera_up_directi"+
    "on": camera_up_direction, "representation_type": 
    representation_type, "legend_bar_position": legend_bar_position, 
    "legend_bar_length": legend_bar_length, "axes_color": axes_color, 
    "size_in_pixels": size_in_pixels, "get_attributes_render": 
    get_attributes_render, "camera_parallel_scale":
    camera_parallel_scale, "camera_rotation": camera_rotation, "legend"+
    "_bar_font": legend_bar_font, "zoom_factor": zoom_factor, "legend_"+
    "bar_font_file": legend_bar_font_file, "plot_x_axis": plot_x_axis,
    "plot_y_axis": plot_y_axis, "plot_z_axis": plot_z_axis, "no_axes":
    no_axes, "component_to_plot": component_to_plot, "resolution_ratio":
    resolution_ratio, "transparent_background": transparent_background,
    "warp_by_vector": warp_by_vector, "warp_scale": warp_scale, "glyph":
    glyph, "glyph_scale": glyph_scale, "display_reference_configuration":
    display_reference_configuration, "clip": clip, "clip_plane_origin":
    clip_plane_origin, "clip_plane_normal_vector": 
    clip_plane_normal_vector, "set_camera_interactively": 
    set_camera_interactively, "background_color": background_color,
    "legend_bar_font_color": legend_bar_font_color, "color_bar_min_val"+
    "ue": color_bar_min_value, "color_bar_max_value": 
    color_bar_max_value, "read_camera_settings_dictionary": 
    read_camera_settings_dictionary, "clip_marker_size": 
    clip_marker_size, "legend_bar_visibility": legend_bar_visibility,
    "clip_marker_color": clip_marker_color, "list_of_markers":
    list_of_markers, "extract_surface": extract_surface, "edges_color":
    edges_color, "edge_thickness": edge_thickness, "clip_type": 
    clip_type, "clip_box_origin": clip_box_origin, "clip_box_lengths_v"+
    "ector": clip_box_lengths_vector, "clip_keep_outside_of_box":
    clip_keep_outside_of_box, "clip_sphere_center": clip_sphere_center, 
    "clip_sphere_radius": clip_sphere_radius, "clip_first_axis": 
    clip_first_axis, "clip_second_axis": clip_second_axis, "number_of_"+
    "discrete_color_ranges": number_of_discrete_color_ranges, "legend_"+
    "bar_title": legend_bar_title},
    execution_rootPath=execution_rootPath, run_as_module=False,
    LIBGL_ALWAYS_SOFTWARE=LIBGL_ALWAYS_SOFTWARE, 
    extra_execution_arguments=extra_execution_arguments)