library(ggplot2)
library(dplyr)
library(mgcv)
library(tools)
readRenviron(".env")
source_dir = Sys.getenv("SOURCE_DIR")
if (source_dir == '') {
  stop("Please specify SOURCE_DIR in .env (see README)", call. = FALSE)
}
colors.levels = c('#EE6100FF', '#1BB6AFFF', '#132157FF') # paletteer::paletteer_d("LaCroixColoR::Apricot")
names(colors.levels) = c('A', 'B', 'C')
slide_files = list.files(path = source_dir, pattern = '*sparhs', full.names = TRUE)
preds_list = setNames(lapply(slide_files, read.csv), tools::file_path_sans_ext(basename(slide_files)))

pca.res = readRDS('./params/pca.RDS')
scaling_df = readRDS('./params/scaling.RDS')
gam_fit = readRDS('./params/gam.RDS')
scaling_gam = readRDS('./params/scaling_gam.RDS')
centers = readRDS('./params/centers.RDS')

apply_scaling <- function(new_data, center, scale) {
  scaled_new <- sweep(new_data, 2, center, '-')
  scaled_new <- sweep(scaled_new, 2, scale, '/')
  return(scaled_new)
}

getSpaRHS = function(df) {
  pca.pred = predict(pca.res, newdata = df[,c('S1','S2','S3')])
  df$PC1 = pca.pred[,'PC1']
  df$PC2 = pca.pred[,'PC2']
  scaled_df = apply_scaling(df[,c('S1', 'S2', 'S3')], unlist(scaling_df[,'scaling_centers']), unlist(scaling_df[,'scaling_scales']))
  df$S1_scale = scaled_df$S1
  df$S2_scale = scaled_df$S2
  df$S3_scale = scaled_df$S3
  df$surv = predict(gam_fit, newdata = df[,c('PC1', 'PC2')])
  df$surv = df$surv - scaling_gam[[1]]
  df$surv = df$surv / scaling_gam[[2]]
  df$cluster = apply(df[,c('PC1', 'PC2', 'surv')], 1, function(row) {
    dists = apply(centers, 1, function(center) sum((row - center)^2))
    which.min(dists)
  })
  SpaRHS_levels = c('A', 'B', 'C')
  df$SpaRHS = ifelse(df$cluster == 1, 'A', ifelse(df$cluster == 2, 'B', 'C'))
  df$SpaRHS = factor(df$SpaRHS, levels = SpaRHS_levels)
  return(df)
}

slides = lapply(names(preds_list), function(slide_id) {
  preds = preds_list[[slide_id]]
  list(
    'S1' = mean(preds$S1),
    'S2' = mean(preds$S2),
    'S3' = mean(preds$S3),
    'mpp_x' = preds[1,'mpp_x'],
    'mpp_y' = preds[1,'mpp_y'],
    'slide_width' = preds[1,'slide_width'],
    'slide_height' = preds[1,'slide_height'],
    'thumb_width' = preds[1,'thumb_width'],
    'thumb_height' = preds[1,'thumb_height']
  )
})
slides = data.frame(bind_rows(slides))
rownames(slides) = names(preds_list)
slides = getSpaRHS(slides[,c('S1', 'S2', 'S3')])
slides$SpaRHS = factor(slides$SpaRHS, levels = c('A', 'B', 'C'))
grid = expand.grid(PC1 = seq(min(c(slides$PC1, -1.561384)), max(c(slides$PC1, 8.45214)), length.out = 600), PC2 = seq(min(c(slides$PC2, -3.235087)), max(c(slides$PC2, 2.957289)), length.out = 800))
grid$surv_prediction = predict(gam_fit, grid)
dist_mat = sapply(1:nrow(centers), function(i) {
  (grid$PC1 - centers[i, "PC1"])^2 +
    (grid$PC2 - centers[i, "PC2"])^2 +
    (grid$surv_prediction - centers[i, "surv_prediction"])^2
})
grid$Region = max.col(-dist_mat)
grid$Region[grid$Region == 1] = 'A'
grid$Region[grid$Region == 2] = 'B'
grid$Region[grid$Region == 3] = 'C'
grid$Region = factor(grid$Region, levels = c('A', 'B', 'C'))
plot.pca = ggplot() +
  geom_point(data = slides, aes(x = PC1, y = PC2, color = SpaRHS)) +
  scale_color_manual(values = colors.levels) +
  geom_raster(data = grid, aes(x = PC1, y = PC2, fill = Region), alpha = 0.1) +
  scale_fill_manual(values = colors.levels) +
  theme_classic() +
  coord_fixed()
ggsave(plot = plot.pca, width = 3000, height = 1800, units = 'px', dpi = 600, filename = file.path(source_dir, 'SpaRHS_PCA.pdf'))

for (slide_id in rownames(slides)) {
  slide_dir = file.path(source_dir, slide_id)
  if (!dir.exists(slide_dir)) dir.create(slide_dir)
  preds = preds_list[[slide_id]]
  mpp_x = preds[1,'mpp_x']
  mpp_y = preds[1,'mpp_y']
  slide_width = preds[1,'slide_width']
  slide_height = preds[1,'slide_height']
  thumb_width = preds[1,'thumb_width']
  thumb_height = preds[1,'thumb_height']
  preds$x = preds$x * slide_width / thumb_width * mpp_x
  preds$y = preds$y * -1 + max(preds$y)
  preds$y = preds$y * slide_height / thumb_height * mpp_y
  for (s in c('S1', 'S2', 'S3')) {
    plot.heat = ggplot(preds, aes(x = x, y = y, z = .data[[s]])) +
      geom_contour_filled(bins = 3) +
      scale_fill_manual(values = c('#089392FF', '#9DCD84FF', '#EAB672FF', '#CF597EFF')) + # paletteer::paletteer_c('grDevices::Temps', n = 4)
      theme_classic() +
      coord_fixed() +
      theme(
        legend.position = 'none',
        plot.margin = margin(0, 0, 0, 0),
        axis.title = element_blank(),
        axis.text = element_blank(),
        axis.ticks = element_blank(),
        axis.line = element_blank()
      )
    ggsave(plot = plot.heat, width = 6000, height = 6000, units = 'px', dpi = 600, filename = file.path(slide_dir, paste0(slide_id, '_Histologic_', s, '_heat.pdf')))
  }
}
write.csv(slides[c('PC1', 'PC2', 'SpaRHS')], file.path(source_dir, 'SpaRHS.csv'), row.names = T)
